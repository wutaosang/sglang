#pragma once

#include <cstdint>

extern "C" int cce_launch_mhc_post_ihc_pre(
    const void* x,
    const void* residual,
    const void* post_mix,
    const void* comb_mix,
    const void* fn,
    const void* hc_scale,
    const void* hc_base,
    const void* norm_weight,
    void* y_out,
    void* residual_mid_out,
    void* post_next_out,
    void* workspace,
    uint32_t shape_m,
    uint32_t shape_h,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit,
    uint32_t norm_weight_is_fp32,
    uint32_t num_aic_cores,
    void* acl_stream,
    const void* fn0 = nullptr,
    const void* fn1 = nullptr,
    void* y_fp8_out = nullptr,
    void* y_sf_out = nullptr);
