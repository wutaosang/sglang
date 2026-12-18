// Adapted from FlashKDA (https://github.com/MoonshotAI/FlashKDA) for sgl-kernel-npu.
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#pragma once

#include <acl/acl.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>

#include <cstdint>
#include <cstdio>
#include <exception>

#include "params.h"

namespace kda_ascend {

class KdaNpuException final : public std::exception
{
    static constexpr uint32_t MAX_MESSAGE_LEN = 2048;
    char message_[MAX_MESSAGE_LEN];

public:
    explicit KdaNpuException(const char *name, const char *file, int line, const char *error)
    {
        snprintf(message_, MAX_MESSAGE_LEN, "%s error (%s:%d): %s", name, file, line, error);
    }

    const char *what() const noexcept override
    {
        return message_;
    }
};

#define KDA_ASSERT_NPU(cond, ...)                                                                                 \
    do {                                                                                                          \
        if (!(cond)) {                                                                                            \
            char _kda_buf[1024];                                                                                  \
            int _kda_len =                                                                                        \
                snprintf(_kda_buf, sizeof(_kda_buf), "Assertion `%s` failed (%s:%d)", #cond, __FILE__, __LINE__); \
            __VA_OPT__(_kda_len += snprintf(_kda_buf + _kda_len, sizeof(_kda_buf) - _kda_len, ": " __VA_ARGS__);) \
            fprintf(stderr, "%s\n", _kda_buf);                                                                    \
            throw kda_ascend::KdaNpuException("Assertion", __FILE__, __LINE__, _kda_buf);                         \
        }                                                                                                         \
    } while (0)

#define KDA_ACLRT_CHECK(call)                                                                             \
    do {                                                                                                  \
        aclError status_ = (call);                                                                        \
        if (status_ != ACL_SUCCESS) {                                                                     \
            char _kda_buf[1024];                                                                          \
            snprintf(_kda_buf, sizeof(_kda_buf), "ACLRT error (%s:%d): %s (code %d)", __FILE__, __LINE__, \
                     aclGetRecentErrMsg(), static_cast<int>(status_));                                    \
            fprintf(stderr, "%s\n", _kda_buf);                                                            \
            throw kda_ascend::KdaNpuException("ACLRT", __FILE__, __LINE__, _kda_buf);                     \
        }                                                                                                 \
    } while (0)

template <typename T>
__aicore__ inline constexpr T ceil_div(T a, T b)
{
    return (a + b - 1) / b;
}

template <typename T>
__aicore__ inline constexpr T ceil_align(T a, T b)
{
    return ((a + b - 1) / b) * b;
}

template <typename T>
__aicore__ inline constexpr T u_min(T a, T b)
{
    return (a < b) ? a : b;
}

template <uint32_t MOD>
__aicore__ inline void plus_one_and_mod(uint32_t &t)
{
    t += 1;
    if (t >= MOD) {
        t -= MOD;
    }
}

template <typename T>
__aicore__ inline __ubuf__ T *resolve_ub_ptr(__ubuf__ T *p)
{
    return p;
}

#if defined(__NPU_DEVICE__) || defined(__ASCC_DEVICE__)
#define KDA_DEV_GM __gm__
#else
#define KDA_DEV_GM
#endif

#define KDA_KERNEL_GM __gm__

template <typename T>
__aicore__ inline KDA_DEV_GM T *unconst_gm(KDA_DEV_GM const T *p)
{
    return const_cast<KDA_DEV_GM T *>(p);
}

__aicore__ inline void kda_sync_all()
{
    asc_sync();
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void kda_pipe_sync(uint32_t event_id = 0)
{
    set_flag(SrcPipe, DstPipe, static_cast<event_t>(event_id));
    wait_flag(SrcPipe, DstPipe, static_cast<event_t>(event_id));
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void kda_pipe_arrive(uint32_t event_id = 0)
{
    set_flag(SrcPipe, DstPipe, static_cast<event_t>(event_id));
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void kda_pipe_wait(uint32_t event_id = 0)
{
    wait_flag(SrcPipe, DstPipe, static_cast<event_t>(event_id));
}

__aicore__ inline void kda_ub_dcci_line(__ubuf__ const void *ptr)
{
    asc_ub_dcci_single(const_cast<__ubuf__ void *>(ptr));
}

__aicore__ inline void kda_gm_dcci_line(KDA_DEV_GM const void *ptr)
{
    __asc_aicore::asc_dcci_single(const_cast<__gm__ void *>(ptr));
}

__aicore__ inline void kda_ub_barrier()
{
    asc_sync_pipe(PIPE_V);
}

__aicore__ inline void kda_gm_dcache_flush()
{
    asc_sync();
    asc_dcci_entire_out();
    asc_sync();
}

template <uint32_t LINES = 8u>
__aicore__ inline void kda_icache_preload()
{
    int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFFll;
    asc_icache_preload(reinterpret_cast<void *>(pc), LINES);
}

__aicore__ inline uint16_t bf16_to_bits(bf16 b)
{
    union {
        bf16 v;
        uint16_t u;
    } conv{b};
    return conv.u;
}

__aicore__ inline float bf16_to_f32(bf16 b)
{
    return AscendC::ToFloat(b);
}

__aicore__ inline bf16 f32_to_bf16(float f)
{
    return AscendC::ToBfloat16(f);
}

__aicore__ inline float kda_round_bf16(float f)
{
    return bf16_to_f32(f32_to_bf16(f));
}

__aicore__ inline uint16_t float_to_bf16_bits(float f)
{
    return bf16_to_bits(f32_to_bf16(f));
}

__aicore__ inline float kda_sqrtf(float x)
{
    return sqrt(x);
}

__aicore__ inline float kda_fmaf(float a, float b, float c)
{
    return a * b + c;
}

__aicore__ inline float kda_expf(float x)
{
    // Hardware-friendly range-reduced degree-6 minimax polynomial exp(x) for scalar __aicore__ code.
    if (x < -87.3f) {
        return 0.0f;
    }
    if (x > 88.3f) {
        x = 88.3f;
    }
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2_HI = 0.693145751953125f;
    constexpr float LN2_LO = 1.4286067653301870e-6f;
    float kf = static_cast<float>(static_cast<int32_t>(x * INV_LN2 + (x >= 0.0f ? 0.5f : -0.5f)));
    float r = (x - kf * LN2_HI) - kf * LN2_LO;
    float p = 0.0013888889f;
    p = p * r + 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int32_t ki = static_cast<int32_t>(kf);
    uint32_t scale_bits = static_cast<uint32_t>(ki + 127) << 23;
    union {
        uint32_t u;
        float f;
    } u2f{scale_bits};
    return p * u2f.f;
}

template <pipe_t PIPE>
__aicore__ inline void cross_core_set_flag_2aiv(uint32_t flag_id)
{
    if ASC_IS_AIC {
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id + 16);
    }
}

template <pipe_t PIPE>
__aicore__ inline void cross_core_wait_flag_2aiv(uint32_t flag_id)
{
    if ASC_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id + 16);
    }
}

}  // namespace kda_ascend
