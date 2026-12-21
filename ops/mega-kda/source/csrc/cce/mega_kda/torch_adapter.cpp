// Torch adapter for the CCE MegaKDA v5.7-ReplaySSM & Zero-Copy Dual-Pool Legacy operator (Ascend 950 / arch 3510),
// exposing torch.ops.cce.mega_recurrent_kda, torch.ops.cce.commit_kda_replayssm, and workspace utilities.
//   - Native SGLang MambaPool ReplaySSM (Fused Lazy Replay + Zero-Snapshot Verify + Multi-Layer Commit)
//   - Decoupled state dtypes: conv_state in {BF16, FP32} x recurrent_state/checkpoint_state in {FP32, BF16}
//   - Synchronous Host dtype/shape/alignment checks with explicit tensor-name diagnostics
//   - Native Full-ND weight support (hardware GM->L1 ND2NZ) + automatic FRACTAL_NZ support
//   - Zero persistent workspace HBM (0.00 MB static): allocates transient workspace directly
//     from PyTorch's NPUCachingAllocator so all layers, batch sizes, and MLP/Attention share
//     one unified memory pool (including ascending/descending NPUGraph capture!).
//   - Zero Python C-API dependency (pure ATen / TORCH_LIBRARY_FRAGMENT); coexists cleanly
//     with libflash_kda_cce.so and libsgl_kernel_npu.so in the same process.
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#ifdef SGL_CPP_CCE_MEGA_KDA

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/GradMode.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "op_host/mega_kda_dispatch.h"
#include "op_host/mega_kda_params.h"

namespace {

inline bool is_npu_tensor(const at::Tensor &t)
{
    return t.device().type() == c10::DeviceType::PrivateUse1;
}

inline void check_same_npu(const at::Tensor &t, const c10::Device &dev, const char *name)
{
    TORCH_CHECK(is_npu_tensor(t) && t.device() == dev,
                name, " must be on the same NPU device (", dev, "), got ", t.device());
}

inline void check_dtype(const at::Tensor &t, at::ScalarType expected, const char *name)
{
    TORCH_CHECK(t.scalar_type() == expected,
                name, " must have dtype ", expected, ", got ", t.scalar_type(),
                " (shape=", t.sizes(), ")");
}

inline void check_dtype_2(
    const at::Tensor &t,
    at::ScalarType exp1,
    at::ScalarType exp2,
    const char *name)
{
    TORCH_CHECK(t.scalar_type() == exp1 || t.scalar_type() == exp2,
                name, " must have dtype ", exp1, " or ", exp2, ", got ", t.scalar_type(),
                " (shape=", t.sizes(), ")");
}

inline void check_dtype_3(
    const at::Tensor &t,
    at::ScalarType exp1,
    at::ScalarType exp2,
    at::ScalarType exp3,
    const char *name)
{
    TORCH_CHECK(t.scalar_type() == exp1 || t.scalar_type() == exp2 || t.scalar_type() == exp3,
                name, " must have dtype ", exp1, ", ", exp2, ", or ", exp3, ", got ", t.scalar_type(),
                " (shape=", t.sizes(), ")");
}

inline bool is_nd_format(const at::Tensor &t)
{
    const auto fmt = at_npu::native::get_npu_format(t);
    return (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NCDHW);
}

inline bool is_nz_format(const at::Tensor &t)
{
    return at_npu::native::get_npu_format(t) == ACL_FORMAT_FRACTAL_NZ;
}

inline void check_nd_format(const at::Tensor &t, const char *name)
{
    TORCH_CHECK(is_nd_format(t), name, " must be ND format (got npu_format=",
                static_cast<int>(at_npu::native::get_npu_format(t)), ")");
}

inline void check_32b_aligned(const at::Tensor &t, const char *name)
{
    if (t.numel() > 0) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 31u) == 0u,
                    name, " data_ptr must be 32-byte aligned for Ascend DMA");
    }
}

inline void check_no_grad_if_enabled(const at::Tensor &t, const char *name)
{
    if (c10::GradMode::is_enabled()) {
        TORCH_CHECK(!t.requires_grad(), name,
                    " requires_grad=True is unsupported (forward-only op; wrap in torch.no_grad())");
    }
}

inline int32_t check_i32_range(int64_t val, const char *name)
{
    TORCH_CHECK(val >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
                    val <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                name, " out of int32 range: ", val);
    return static_cast<int32_t>(val);
}

inline void check_mx_scale_tensor(
    const at::Tensor &sc,
    int64_t expected_rows,
    int64_t expected_k,
    const c10::Device &dev,
    const char *name)
{
    check_same_npu(sc, dev, name);
    check_no_grad_if_enabled(sc, name);
    check_dtype_2(sc, at::kByte, at::kFloat8_e8m0fnu, name);
    check_nd_format(sc, name);
    check_32b_aligned(sc, name);
    TORCH_CHECK(sc.is_contiguous(), name, " must be contiguous ND, got strides=", sc.strides());
    const int64_t k_sc = expected_k / 32;
    const bool ok_2d = (sc.dim() == 2 && sc.size(0) == expected_rows && sc.size(1) == k_sc);
    const bool ok_3d = (sc.dim() == 3 && sc.size(0) == expected_rows && sc.size(1) == k_sc / 2 && sc.size(2) == 2);
    TORCH_CHECK(ok_2d || ok_3d,
                name, " must have shape [", expected_rows, ", ", k_sc, "] or [", expected_rows, ", ", k_sc / 2, ", 2], got ",
                sc.sizes());
}

inline void check_mx_scale_meta(
    const at::Tensor &sc,
    int64_t expected_rows,
    int64_t expected_k,
    const char *name)
{
    check_dtype_2(sc, at::kByte, at::kFloat8_e8m0fnu, name);
    const int64_t k_sc = expected_k / 32;
    const bool ok_2d = (sc.dim() == 2 && sc.size(0) == expected_rows && sc.size(1) == k_sc);
    const bool ok_3d = (sc.dim() == 3 && sc.size(0) == expected_rows && sc.size(1) == k_sc / 2 && sc.size(2) == 2);
    TORCH_CHECK(ok_2d || ok_3d,
                name, " must have shape [", expected_rows, ", ", k_sc, "] or [", expected_rows, ", ", k_sc / 2, ", 2], got ",
                sc.sizes());
}

inline void check_weight_format(const at::Tensor &w, bool expect_nd, const char *name)
{
    if (expect_nd) {
        TORCH_CHECK(is_nd_format(w), name, " must be ND format to match qkv_projection_weight (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(w)), ")");
        TORCH_CHECK(w.is_contiguous(), name, " must be contiguous when using ND weight format");
    } else {
        TORCH_CHECK(is_nz_format(w), name, " must be FRACTAL_NZ format to match qkv_projection_weight (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(w)), ")");
    }
    check_32b_aligned(w, name);
}

inline uint32_t get_env_max_group_rows()
{
    static const uint32_t val = []() -> uint32_t {
        if (const char *env = std::getenv("MEGAKDA_MAX_GROUP_ROWS")) {
            const int v = std::atoi(env);
            if (v >= 128 && v <= 8192) {
                return static_cast<uint32_t>(v);
            }
        }
        return 0u;
    }();
    return val;
}

inline uint32_t get_env_runtime_flags()
{
    static const uint32_t base_flags = []() -> uint32_t {
        uint32_t f = 0u;
        if (const char *env = std::getenv("MEGAKDA_L2_WEIGHT_PERSIST")) {
            if (std::atoi(env) != 0) {
                f |= megakda::MKDA_FLAG_L2_WEIGHT_PERSIST;
            }
        }
        if (const char *env = std::getenv("MEGAKDA_STATE_L2_NORMAL")) {
            if (std::atoi(env) != 0) {
                f |= megakda::MKDA_FLAG_STATE_L2_NORMAL;
            }
        }
        if (const char *env = std::getenv("MEGAKDA_DISABLE_BAL28_M1")) {
            if (std::atoi(env) != 0) {
                f |= megakda::MKDA_FLAG_DISABLE_BAL28_M1;
            }
        }
        return f;
    }();
    uint32_t f = base_flags;
    if (const char *env = std::getenv("MEGAKDA_DISABLE_HP_STREAM")) {
        if (std::atoi(env) != 0) {
            f |= megakda::MKDA_FLAG_DISABLE_HP_STREAM;
        }
    }
    if (const char *env = std::getenv("MEGAKDA_HP_TARGET_PANELS")) {
        const int k = std::atoi(env);
        if (k >= 3 && k <= static_cast<int>(megakda::MAX_HEAD_PANELS)) {
            f |= (static_cast<uint32_t>(k) << megakda::MKDA_FLAG_HP_PANELS_SHIFT);
        }
    }
    return f;
}

int64_t mega_kda_workspace_bytes_impl(
    int64_t B,
    int64_t S,
    int64_t N,
    bool has_ext_gate,
    int64_t gate_rank,
    bool is_mxfp8,
    int64_t H)
{
    TORCH_CHECK(B >= 0 && B <= (1LL << 24) && S > 0 && S <= static_cast<int64_t>(megakda::MAX_S) &&
                    N > 0 && N <= static_cast<int64_t>(megakda::MAX_N),
                "Expected B in [0, 2^24], S in [1, ", megakda::MAX_S, "], N in [1, ", megakda::MAX_N,
                "]; got B=", B, " S=", S, " N=", N);
    TORCH_CHECK(gate_rank >= 0 && gate_rank <= 65536 &&
                    (gate_rank == 0 || (gate_rank >= 16 && (gate_rank % 16) == 0)),
                "gate_rank must be 0 or a multiple of 16 in [16, 65536], got ", gate_rank);
    TORCH_CHECK(!(has_ext_gate && gate_rank > 0),
                "has_ext_gate=True and gate_rank>0 are mutually exclusive");
    TORCH_CHECK(H >= 0 && (H == 0 || (H % 64) == 0), "H must be 0 or a multiple of 64, got ", H);
    if (B == 0) {
        return 0;
    }
    const uint32_t runtime_flags = get_env_runtime_flags();
    const auto sc = megakda::plan_group_schedule(
        static_cast<uint32_t>(B), static_cast<uint32_t>(S), static_cast<uint32_t>(N), get_env_max_group_rows(), is_mxfp8);
    const uint32_t group_m_tiles = megakda::mkda_ceil_div(sc.group_b, sc.m_tile_seqs);
    const bool need_raw_qkv =
        (sc.num_slots > 1u) ||
        ((sc.num_groups == 1u) &&
         (megakda::use_bal28_single_group(group_m_tiles, sc.group_rows, static_cast<uint32_t>(N), runtime_flags) ||
          megakda::use_head_panel_stream_ws(group_m_tiles, static_cast<uint32_t>(B), static_cast<uint32_t>(S), static_cast<uint32_t>(N), runtime_flags)));
    const auto layout = megakda::compute_workspace_layout(
        sc.group_rows, static_cast<uint32_t>(N), sc.num_slots, has_ext_gate, need_raw_qkv,
        static_cast<uint32_t>(gate_rank), 0u, static_cast<uint32_t>(H), false,
        is_mxfp8, static_cast<uint32_t>(B * S), is_mxfp8 && (H > 0));
    return static_cast<int64_t>(layout.total_bytes);
}

int64_t mega_kda_cached_workspace_bytes_impl()
{
    return 0;
}

void mega_kda_clear_workspace_cache_impl() {}

at::Tensor mega_recurrent_kda_meta(
    const at::Tensor &hidden_states,
    const at::Tensor &qkv_projection_weight,
    const at::Tensor &decay_projection_a_weight,
    const at::Tensor &decay_projection_b_weight,
    const at::Tensor &beta_projection_weight,
    const c10::optional<at::Tensor> & /*output_gate_projection_weight*/,
    const at::Tensor & /*output_norm_weight*/,
    const at::Tensor &output_projection_weight,
    const at::Tensor &conv1d_weight,
    at::Tensor &conv_state,
    at::Tensor &recurrent_state,
    const at::Tensor &conv_state_indices,
    const at::Tensor & /*ssm_state_indices*/,
    const c10::optional<at::Tensor> & /*conv_num_accepted_tokens*/,
    const c10::optional<at::Tensor> & /*num_accepted_tokens*/,
    const at::Tensor &A_log,
    const at::Tensor & /*dt_bias*/,
    double /*scale*/,
    double /*lower_bound*/,
    double /*rms_norm_eps*/,
    const c10::optional<at::Tensor> &output_gate,
    const c10::optional<at::Tensor> & /*replayssm_rawv*/,
    const c10::optional<at::Tensor> & /*replayssm_rawk*/,
    const c10::optional<at::Tensor> & /*replayssm_g*/,
    const c10::optional<at::Tensor> & /*replayssm_beta*/,
    const c10::optional<at::Tensor> & /*replayssm_ring_indices*/,
    const c10::optional<at::Tensor> & /*replayssm_track_indices*/,
    const c10::optional<at::Tensor> & /*replayssm_steps_to_track*/,
    c10::optional<int64_t> /*pad_slot_id*/,
    const c10::optional<at::Tensor> &initial_state_source,
    const c10::optional<at::Tensor> &initial_state_indices,
    c10::optional<int64_t> head_start_opt,
    c10::optional<int64_t> head_end_opt,
    const c10::optional<at::Tensor> &output_gate_a_weight,
    const c10::optional<at::Tensor> &output_gate_b_weight,
    const c10::optional<at::Tensor> &query_start_loc,
    c10::optional<int64_t> seq_len_opt,
    const c10::optional<at::Tensor> &qkv_projection_weight_scale,
    const c10::optional<at::Tensor> &decay_projection_a_weight_scale,
    const c10::optional<at::Tensor> &beta_projection_weight_scale,
    const c10::optional<at::Tensor> &output_projection_weight_scale,
    const c10::optional<at::Tensor> &output_gate_a_weight_scale,
    const c10::optional<at::Tensor> &hidden_states_scale,
    int64_t mx_quant_scale_alg,
    const c10::optional<at::Tensor> &seq_gather_src,
    const c10::optional<at::Tensor> &seq_gather_dst,
    const c10::optional<at::Tensor> &seq_pad_mask,
    const c10::optional<at::Tensor> &seq_out_zero_mask,
    const c10::optional<at::Tensor> &out,
    const c10::optional<at::Tensor> &tp_peer_sym_ptrs,
    int64_t tp_rank,
    int64_t tp_world_size,
    const c10::optional<at::Tensor> &tp_epoch)
{
    const bool weight_mxfp8 = (qkv_projection_weight.scalar_type() == at::kFloat8_e4m3fn);
    const bool has_qkv_sc  = qkv_projection_weight_scale.has_value() && qkv_projection_weight_scale.value().defined();
    const bool has_fa_sc   = decay_projection_a_weight_scale.has_value() && decay_projection_a_weight_scale.value().defined();
    const bool has_beta_sc = beta_projection_weight_scale.has_value() && beta_projection_weight_scale.value().defined();
    const bool has_o_sc    = output_projection_weight_scale.has_value() && output_projection_weight_scale.value().defined();
    const bool has_ga_sc   = output_gate_a_weight_scale.has_value() && output_gate_a_weight_scale.value().defined();
    const bool has_hid_sc  = hidden_states_scale.has_value() && hidden_states_scale.value().defined();
    const bool has_sg_src  = seq_gather_src.has_value() && seq_gather_src.value().defined();
    const bool has_sg_dst  = seq_gather_dst.has_value() && seq_gather_dst.value().defined();
    const bool has_pad_msk = seq_pad_mask.has_value() && seq_pad_mask.value().defined();
    const bool has_out_msk = seq_out_zero_mask.has_value() && seq_out_zero_mask.value().defined();
    const bool has_out     = out.has_value() && out.value().defined();
    const bool has_tp      = (tp_world_size > 1);
    TORCH_CHECK(tp_world_size >= 1 && tp_world_size <= static_cast<int64_t>(megakda::KDA_TP_MAX_WORLD),
                "tp_world_size must be in [1, ", megakda::KDA_TP_MAX_WORLD, "], got ", tp_world_size);
    TORCH_CHECK(tp_rank >= 0 && tp_rank < tp_world_size,
                "tp_rank must be in [0, ", tp_world_size, "), got ", tp_rank);
    if (has_tp) {
        TORCH_CHECK(tp_peer_sym_ptrs.has_value() && tp_peer_sym_ptrs.value().defined(),
                    "tp_world_size > 1 requires tp_peer_sym_ptrs");
        TORCH_CHECK(tp_epoch.has_value() && tp_epoch.value().defined(),
                    "tp_world_size > 1 requires tp_epoch");
    }
    TORCH_CHECK(!has_pad_msk || has_sg_src, "seq_pad_mask requires seq_gather_src");
    TORCH_CHECK(!has_out_msk || has_sg_dst, "seq_out_zero_mask requires seq_gather_dst");

    if (weight_mxfp8) {
        TORCH_CHECK(mx_quant_scale_alg == 0 || mx_quant_scale_alg == 1,
                    "mx_quant_scale_alg must be 0 or 1, got ", mx_quant_scale_alg);
        TORCH_CHECK(has_qkv_sc && has_fa_sc && has_beta_sc && has_o_sc,
                    "MXFP8 mode requires qkv/decay_a/beta/output_projection weight_scale tensors");
        if (has_hid_sc) {
            check_dtype(hidden_states, at::kFloat8_e4m3fn, "hidden_states");
        } else {
            check_dtype(hidden_states, at::kBFloat16, "hidden_states");
        }
        check_dtype(decay_projection_a_weight, at::kFloat8_e4m3fn, "decay_projection_a_weight");
        check_dtype(decay_projection_b_weight, at::kBFloat16, "decay_projection_b_weight");
        check_dtype(beta_projection_weight, at::kFloat8_e4m3fn, "beta_projection_weight");
        check_dtype(output_projection_weight, at::kFloat8_e4m3fn, "output_projection_weight");
    } else {
        TORCH_CHECK(!has_qkv_sc && !has_fa_sc && !has_beta_sc && !has_o_sc && !has_ga_sc && !has_hid_sc,
                    "MXFP8 *_scale tensors require float8_e4m3fn qkv_projection_weight");
        check_dtype(hidden_states, at::kBFloat16, "hidden_states");
    }
    TORCH_CHECK(hidden_states.dim() == 3 || hidden_states.dim() == 2,
                "hidden_states must be 3D [B, S, H] or 2D [T, H], got shape=", hidden_states.sizes());
    check_dtype_2(conv1d_weight, at::kBFloat16, at::kFloat, "conv1d_weight");
    check_dtype_2(conv_state, at::kBFloat16, at::kFloat, "conv_state");
    check_dtype_2(recurrent_state, at::kFloat, at::kBFloat16, "recurrent_state");
    TORCH_CHECK(recurrent_state.dim() == 4 || recurrent_state.dim() == 5,
                "recurrent_state must be 4D [R, N, 128, 128] or 5D [R, L>=S, N, 128, 128], got shape=",
                recurrent_state.sizes());
    const bool has_init_src = initial_state_source.has_value() && initial_state_source.value().defined();
    const bool has_init_idx = initial_state_indices.has_value() && initial_state_indices.value().defined();
    TORCH_CHECK(has_init_src == has_init_idx,
                "initial_state_source and initial_state_indices must be both provided or both None");
    if (has_init_src) {
        check_dtype_2(initial_state_source.value(), at::kFloat, at::kBFloat16, "initial_state_source");
        TORCH_CHECK(initial_state_source.value().dim() == 4,
                    "initial_state_source must be 4D [R_src, N, 128, 128], got shape=",
                    initial_state_source.value().sizes());
    }
    TORCH_CHECK(head_start_opt.has_value() == head_end_opt.has_value(),
                "head_start and head_end must be both provided or both None");
    int64_t meta_B = 0;
    int64_t meta_B_in = 0;
    int64_t meta_B_out = 0;
    int64_t meta_S = 1;
    int64_t meta_H = 0;
    if (has_tp) {
        int64_t meta_B_local = 0;
        if (hidden_states.dim() == 3) {
            meta_B_local = hidden_states.size(0);
            meta_S = hidden_states.size(1);
            meta_H = hidden_states.size(2);
            if (seq_len_opt.has_value()) {
                TORCH_CHECK(seq_len_opt.value() == meta_S, "seq_len must match hidden_states.size(1)");
            }
        } else {
            const int64_t T = hidden_states.size(0);
            meta_H = hidden_states.size(1);
            if (seq_len_opt.has_value()) {
                meta_S = seq_len_opt.value();
                TORCH_CHECK(meta_S > 0 && meta_S <= static_cast<int64_t>(megakda::MAX_S) && (T % meta_S) == 0,
                            "2D hidden_states rows T=", T, " must be divisible by seq_len=", meta_S);
                meta_B_local = T / meta_S;
            } else {
                const int64_t b_ref = has_sg_src ? seq_gather_src.value().size(0) : conv_state_indices.numel();
                TORCH_CHECK(b_ref > 0 && (b_ref % tp_world_size) == 0,
                            "TP mode without seq_len requires global B divisible by tp_world_size");
                meta_B_local = b_ref / tp_world_size;
                TORCH_CHECK(T == 0 || (T % meta_B_local) == 0, "T must be divisible by B_local");
                meta_S = (T == 0) ? 1 : (T / meta_B_local);
            }
        }
        meta_B_in = meta_B_local;
        meta_B = has_sg_src ? seq_gather_src.value().size(0) : (tp_world_size * meta_B_local);
        if (has_sg_dst) {
            const int64_t b_out_g = seq_gather_dst.value().size(0);
            TORCH_CHECK((b_out_g % tp_world_size) == 0, "seq_gather_dst length must be divisible by tp_world_size");
            meta_B_out = b_out_g / tp_world_size;
        } else {
            meta_B_out = meta_B_local;
        }
    } else if (has_sg_src) {
        const auto &sgs = seq_gather_src.value();
        check_dtype_2(sgs, at::kInt, at::kLong, "seq_gather_src");
        TORCH_CHECK(sgs.dim() == 1, "seq_gather_src must be 1D [B], got shape=", sgs.sizes());
        meta_B = sgs.size(0);
        if (has_pad_msk) {
            const auto &pm = seq_pad_mask.value();
            check_dtype_2(pm, at::kBool, at::kByte, "seq_pad_mask");
            TORCH_CHECK(pm.dim() == 1 && pm.size(0) == meta_B,
                        "seq_pad_mask must be 1D [B], got shape=", pm.sizes());
        }
        if (hidden_states.dim() == 3) {
            meta_B_in = hidden_states.size(0);
            meta_S = hidden_states.size(1);
            meta_H = hidden_states.size(2);
            if (seq_len_opt.has_value()) {
                TORCH_CHECK(seq_len_opt.value() == meta_S, "seq_len must match hidden_states.size(1)");
            }
        } else {
            const int64_t T = hidden_states.size(0);
            meta_H = hidden_states.size(1);
            if (seq_len_opt.has_value()) {
                meta_S = seq_len_opt.value();
                TORCH_CHECK(meta_S > 0 && meta_S <= static_cast<int64_t>(megakda::MAX_S) && (T % meta_S) == 0,
                            "2D hidden_states rows T=", T, " must be divisible by seq_len=", meta_S);
                meta_B_in = T / meta_S;
            } else if (meta_B > 0 && T > 0 && (T % meta_B) == 0 && (T / meta_B) <= static_cast<int64_t>(megakda::MAX_S)) {
                meta_S = T / meta_B;
                meta_B_in = meta_B;
            } else if (T == 0) {
                meta_S = 1;
                meta_B_in = 0;
            } else {
                TORCH_CHECK(false, "2D hidden_states [T, H] with seq_gather_src requires explicit seq_len when T % B != 0");
            }
        }
    } else if (hidden_states.dim() == 3) {
        meta_B = hidden_states.size(0);
        meta_B_in = meta_B;
        meta_S = hidden_states.size(1);
        meta_H = hidden_states.size(2);
        if (seq_len_opt.has_value()) {
            TORCH_CHECK(seq_len_opt.value() == meta_S, "seq_len must match hidden_states.size(1)");
        }
    } else {
        const int64_t T = hidden_states.size(0);
        meta_H = hidden_states.size(1);
        if (query_start_loc.has_value() && query_start_loc.value().defined()) {
            TORCH_CHECK(query_start_loc.value().dim() == 1 && query_start_loc.value().size(0) >= 1,
                        "query_start_loc must be 1D [B+1], got shape=", query_start_loc.value().sizes());
            meta_B = query_start_loc.value().size(0) - 1;
        } else {
            meta_B = (T == 0) ? 0 : conv_state_indices.numel();
        }
        meta_B_in = meta_B;
        if (seq_len_opt.has_value()) {
            meta_S = seq_len_opt.value();
        } else if (meta_B > 0 && T > 0 && (T % meta_B) == 0 && (T / meta_B) <= static_cast<int64_t>(megakda::MAX_S)) {
            meta_S = T / meta_B;
        } else if (meta_B == 0 || T == 0) {
            meta_S = 1;
        } else {
            TORCH_CHECK(false, "2D hidden_states [T, H] with T not divisible by B requires explicit seq_len");
        }
    }
    if (!has_tp) {
    if (has_sg_dst) {
        const auto &sgd = seq_gather_dst.value();
        check_dtype_2(sgd, at::kInt, at::kLong, "seq_gather_dst");
        TORCH_CHECK(sgd.dim() == 1, "seq_gather_dst must be 1D [B_out], got shape=", sgd.sizes());
        meta_B_out = sgd.size(0);
        if (has_out_msk) {
            const auto &om = seq_out_zero_mask.value();
            check_dtype_2(om, at::kBool, at::kByte, "seq_out_zero_mask");
            TORCH_CHECK(om.dim() == 1 && om.size(0) == meta_B_out,
                        "seq_out_zero_mask must be 1D [B_out], got shape=", om.sizes());
        }
    } else {
        meta_B_out = meta_B;
    }
    }
    TORCH_CHECK(meta_B >= 0 && meta_B <= (1LL << 24) &&
                    meta_S > 0 && meta_S <= static_cast<int64_t>(megakda::MAX_S),
                "Unsupported B or S (max S=", megakda::MAX_S, ")");
    TORCH_CHECK(meta_H > 0 && (meta_H % 128) == 0,
                "H must be a multiple of 128");
    const int64_t meta_n = head_start_opt.has_value()
        ? (head_end_opt.value() - head_start_opt.value())
        : A_log.numel();
    TORCH_CHECK(A_log.dim() >= 1 && meta_n > 0 && meta_n <= static_cast<int64_t>(megakda::MAX_N),
                "Active head count N must be in [1, ", megakda::MAX_N, "]");
    const bool has_ext_gate = output_gate.has_value() && output_gate.value().defined();
    const bool has_ga = output_gate_a_weight.has_value() && output_gate_a_weight.value().defined();
    const bool has_gb = output_gate_b_weight.has_value() && output_gate_b_weight.value().defined();
    TORCH_CHECK(has_ga == has_gb,
                "output_gate_a_weight and output_gate_b_weight must be both provided or both None");
    TORCH_CHECK(!(has_ext_gate && has_ga),
                "output_gate and (output_gate_a_weight, output_gate_b_weight) are mutually exclusive");
    if (has_sg_src || has_sg_dst || has_tp) {
        TORCH_CHECK(weight_mxfp8 && has_ga,
                    "seq_gather / in-kernel TP require MXFP8 weights with low-rank output gate");
    }
    if (weight_mxfp8) {
        TORCH_CHECK(has_ext_gate || has_ga,
                    "MXFP8 mode requires either external output_gate or fused low-rank (output_gate_a_weight, output_gate_b_weight)");
        TORCH_CHECK(has_ga == has_ga_sc,
                    "output_gate_a_weight_scale must be provided iff output_gate_a_weight is provided in MXFP8 mode");
        check_mx_scale_meta(qkv_projection_weight_scale.value(), qkv_projection_weight.size(0), meta_H, "qkv_projection_weight_scale");
        check_mx_scale_meta(decay_projection_a_weight_scale.value(), 128, meta_H, "decay_projection_a_weight_scale");
        check_mx_scale_meta(beta_projection_weight_scale.value(), beta_projection_weight.size(0), meta_H, "beta_projection_weight_scale");
        check_mx_scale_meta(output_projection_weight_scale.value(), meta_H, output_projection_weight.size(1), "output_projection_weight_scale");
        if (has_hid_sc) {
            const auto &hsc = hidden_states_scale.value();
            check_dtype_2(hsc, at::kByte, at::kFloat8_e8m0fnu, "hidden_states_scale");
            const int64_t h_sc = meta_H / 32;
            const bool hs_ok = (hidden_states.dim() == 3)
                ? ((hsc.dim() == 3 && hsc.size(0) == meta_B_in && hsc.size(1) == meta_S && hsc.size(2) == h_sc) ||
                   (hsc.dim() == 4 && hsc.size(0) == meta_B_in && hsc.size(1) == meta_S && hsc.size(2) == h_sc / 2 && hsc.size(3) == 2) ||
                   (hsc.dim() == 2 && hsc.size(0) == meta_B_in * meta_S && hsc.size(1) == h_sc) ||
                   (hsc.dim() == 3 && hsc.size(0) == meta_B_in * meta_S && hsc.size(1) == h_sc / 2 && hsc.size(2) == 2))
                : ((hsc.dim() == 2 && hsc.size(0) == hidden_states.size(0) && hsc.size(1) == h_sc) ||
                   (hsc.dim() == 3 && hsc.size(0) == hidden_states.size(0) && hsc.size(1) == h_sc / 2 && hsc.size(2) == 2));
            TORCH_CHECK(hs_ok, "hidden_states_scale shape ", hsc.sizes(),
                        " does not match hidden_states shape ", hidden_states.sizes());
        }
    }
    if (has_ga) {
        const auto &ga = output_gate_a_weight.value();
        const auto &gb = output_gate_b_weight.value();
        const int64_t P = meta_n * static_cast<int64_t>(megakda::HEAD_DIM);
        check_dtype(ga, weight_mxfp8 ? at::kFloat8_e4m3fn : at::kBFloat16, "output_gate_a_weight");
        check_dtype(gb, at::kBFloat16, "output_gate_b_weight");
        TORCH_CHECK(ga.dim() == 2 && ga.size(1) == meta_H,
                    "output_gate_a_weight must be 2D [r, H], got shape=", ga.sizes());
        const int64_t r = ga.size(0);
        TORCH_CHECK(r >= 16 && (r % 16) == 0 && r <= 65536,
                    "output_gate_a_weight rank r must be a multiple of 16 in [16, 65536], got r=", r);
        TORCH_CHECK(gb.dim() == 2 && (gb.size(0) % 128) == 0 && gb.size(1) == r &&
                        (gb.size(0) == P || (head_start_opt.has_value() && gb.size(0) >= head_end_opt.value() * 128)),
                    "output_gate_b_weight must be 2D [P, r] (or full [P_total, r]), got shape=", gb.sizes());
        if (weight_mxfp8) {
            check_mx_scale_meta(output_gate_a_weight_scale.value(), r, meta_H, "output_gate_a_weight_scale");
        }
    }
    if (has_out) {
        const auto &ot = out.value();
        check_dtype(ot, at::kBFloat16, "out");
        return at::empty(ot.sizes(), ot.options());
    }
    if (has_sg_dst || has_sg_src || has_tp) {
        if (hidden_states.dim() == 2) {
            return at::empty({meta_B_out * meta_S, meta_H}, hidden_states.options().dtype(at::kBFloat16));
        }
        return at::empty({meta_B_out, meta_S, meta_H}, hidden_states.options().dtype(at::kBFloat16));
    }
    return at::empty(hidden_states.sizes(), hidden_states.options().dtype(at::kBFloat16));
}

at::Tensor mega_recurrent_kda_npu(
    const at::Tensor &hidden_states,
    const at::Tensor &qkv_projection_weight,
    const at::Tensor &decay_projection_a_weight,
    const at::Tensor &decay_projection_b_weight,
    const at::Tensor &beta_projection_weight,
    const c10::optional<at::Tensor> &output_gate_projection_weight,
    const at::Tensor &output_norm_weight,
    const at::Tensor &output_projection_weight,
    const at::Tensor &conv1d_weight,
    at::Tensor &conv_state,
    at::Tensor &recurrent_state,
    const at::Tensor &conv_state_indices,
    const at::Tensor &ssm_state_indices,
    const c10::optional<at::Tensor> &conv_num_accepted_tokens,
    const c10::optional<at::Tensor> &num_accepted_tokens,
    const at::Tensor &A_log,
    const at::Tensor &dt_bias,
    double scale,
    double lower_bound,
    double rms_norm_eps,
    const c10::optional<at::Tensor> &output_gate,
    const c10::optional<at::Tensor> &replayssm_rawv,
    const c10::optional<at::Tensor> &replayssm_rawk,
    const c10::optional<at::Tensor> &replayssm_g,
    const c10::optional<at::Tensor> &replayssm_beta,
    const c10::optional<at::Tensor> &replayssm_ring_indices,
    const c10::optional<at::Tensor> &replayssm_track_indices,
    const c10::optional<at::Tensor> &replayssm_steps_to_track,
    c10::optional<int64_t> pad_slot_id_opt,
    const c10::optional<at::Tensor> &initial_state_source,
    const c10::optional<at::Tensor> &initial_state_indices,
    c10::optional<int64_t> head_start_opt,
    c10::optional<int64_t> head_end_opt,
    const c10::optional<at::Tensor> &output_gate_a_weight,
    const c10::optional<at::Tensor> &output_gate_b_weight,
    const c10::optional<at::Tensor> &query_start_loc,
    c10::optional<int64_t> seq_len_opt,
    const c10::optional<at::Tensor> &qkv_projection_weight_scale,
    const c10::optional<at::Tensor> &decay_projection_a_weight_scale,
    const c10::optional<at::Tensor> &beta_projection_weight_scale,
    const c10::optional<at::Tensor> &output_projection_weight_scale,
    const c10::optional<at::Tensor> &output_gate_a_weight_scale,
    const c10::optional<at::Tensor> &hidden_states_scale,
    int64_t mx_quant_scale_alg,
    const c10::optional<at::Tensor> &seq_gather_src,
    const c10::optional<at::Tensor> &seq_gather_dst,
    const c10::optional<at::Tensor> &seq_pad_mask,
    const c10::optional<at::Tensor> &seq_out_zero_mask,
    const c10::optional<at::Tensor> &out,
    const c10::optional<at::Tensor> &tp_peer_sym_ptrs,
    int64_t tp_rank,
    int64_t tp_world_size,
    const c10::optional<at::Tensor> &tp_epoch)
{
    // 1. Validate dimensions, devices, formats & dtypes synchronously on Host
    TORCH_CHECK(is_npu_tensor(hidden_states), "hidden_states must be on NPU");
    const c10::Device device = hidden_states.device();
    const bool weight_mxfp8 = (qkv_projection_weight.scalar_type() == at::kFloat8_e4m3fn);
    const bool has_qkv_sc  = qkv_projection_weight_scale.has_value() && qkv_projection_weight_scale.value().defined();
    const bool has_fa_sc   = decay_projection_a_weight_scale.has_value() && decay_projection_a_weight_scale.value().defined();
    const bool has_beta_sc = beta_projection_weight_scale.has_value() && beta_projection_weight_scale.value().defined();
    const bool has_o_sc    = output_projection_weight_scale.has_value() && output_projection_weight_scale.value().defined();
    const bool has_ga_sc   = output_gate_a_weight_scale.has_value() && output_gate_a_weight_scale.value().defined();
    const bool has_hid_sc  = hidden_states_scale.has_value() && hidden_states_scale.value().defined();
    const bool hidden_is_prequant_fp8 = weight_mxfp8 && has_hid_sc;

    if (weight_mxfp8) {
        TORCH_CHECK(mx_quant_scale_alg == 0 || mx_quant_scale_alg == 1,
                    "mx_quant_scale_alg must be 0 or 1, got ", mx_quant_scale_alg);
        TORCH_CHECK(has_qkv_sc && has_fa_sc && has_beta_sc && has_o_sc,
                    "MXFP8 mode requires qkv_projection_weight_scale, decay_projection_a_weight_scale, "
                    "beta_projection_weight_scale, and output_projection_weight_scale");
        if (hidden_is_prequant_fp8) {
            check_dtype(hidden_states, at::kFloat8_e4m3fn, "hidden_states");
        } else {
            check_dtype(hidden_states, at::kBFloat16, "hidden_states");
        }
    } else {
        TORCH_CHECK(!has_qkv_sc && !has_fa_sc && !has_beta_sc && !has_o_sc && !has_ga_sc && !has_hid_sc,
                    "MXFP8 *_scale tensors require float8_e4m3fn qkv_projection_weight");
        check_dtype(hidden_states, at::kBFloat16, "hidden_states");
    }
    const bool hidden_is_2d = (hidden_states.dim() == 2);
    TORCH_CHECK((hidden_states.dim() == 3 || hidden_is_2d) && hidden_states.is_contiguous(),
                "hidden_states must be contiguous [B, S, H] or [T, H], got shape=", hidden_states.sizes());
    check_nd_format(hidden_states, "hidden_states");
    check_32b_aligned(hidden_states, "hidden_states");
    check_no_grad_if_enabled(hidden_states, "hidden_states");

    check_same_npu(qkv_projection_weight, device, "qkv_projection_weight");
    check_same_npu(decay_projection_a_weight, device, "decay_projection_a_weight");
    check_same_npu(decay_projection_b_weight, device, "decay_projection_b_weight");
    check_same_npu(beta_projection_weight, device, "beta_projection_weight");
    check_same_npu(output_norm_weight, device, "output_norm_weight");
    check_same_npu(output_projection_weight, device, "output_projection_weight");
    check_same_npu(conv1d_weight, device, "conv1d_weight");
    check_same_npu(conv_state, device, "conv_state");
    check_same_npu(recurrent_state, device, "recurrent_state");
    check_same_npu(conv_state_indices, device, "conv_state_indices");
    check_same_npu(ssm_state_indices, device, "ssm_state_indices");
    check_same_npu(A_log, device, "A_log");
    check_same_npu(dt_bias, device, "dt_bias");

    check_no_grad_if_enabled(qkv_projection_weight, "qkv_projection_weight");
    check_no_grad_if_enabled(decay_projection_a_weight, "decay_projection_a_weight");
    check_no_grad_if_enabled(decay_projection_b_weight, "decay_projection_b_weight");
    check_no_grad_if_enabled(beta_projection_weight, "beta_projection_weight");
    check_no_grad_if_enabled(output_norm_weight, "output_norm_weight");
    check_no_grad_if_enabled(output_projection_weight, "output_projection_weight");
    check_no_grad_if_enabled(conv1d_weight, "conv1d_weight");
    check_no_grad_if_enabled(conv_state, "conv_state");
    check_no_grad_if_enabled(recurrent_state, "recurrent_state");
    check_no_grad_if_enabled(A_log, "A_log");
    check_no_grad_if_enabled(dt_bias, "dt_bias");

    uint32_t idx_i64_mask = 0u;
    const bool has_qstart = query_start_loc.has_value() && query_start_loc.value().defined();
    const void *qstart_ptr = nullptr;
    uint32_t qstart_b = 0u;
    if (has_qstart) {
        const auto &qs = query_start_loc.value();
        check_same_npu(qs, device, "query_start_loc");
        check_dtype_2(qs, at::kInt, at::kLong, "query_start_loc");
        check_nd_format(qs, "query_start_loc");
        TORCH_CHECK(qs.dim() == 1 && qs.is_contiguous() && qs.size(0) >= 1,
                    "query_start_loc must be contiguous 1D INT32/INT64 [B_loc + 1], got shape=", qs.sizes());
        qstart_ptr = qs.data_ptr();
        qstart_b = static_cast<uint32_t>(qs.size(0) - 1);
        if (qs.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_QSTART_LOC;
        }
    }

    const bool has_sg_src  = seq_gather_src.has_value() && seq_gather_src.value().defined();
    const bool has_sg_dst  = seq_gather_dst.has_value() && seq_gather_dst.value().defined();
    const bool has_pad_msk = seq_pad_mask.has_value() && seq_pad_mask.value().defined();
    const bool has_out_msk = seq_out_zero_mask.has_value() && seq_out_zero_mask.value().defined();
    const bool has_out     = out.has_value() && out.value().defined();
    const bool has_tp      = (tp_world_size > 1);
    TORCH_CHECK(tp_world_size >= 1 && tp_world_size <= static_cast<int64_t>(megakda::KDA_TP_MAX_WORLD),
                "tp_world_size must be in [1, ", megakda::KDA_TP_MAX_WORLD, "], got ", tp_world_size);
    TORCH_CHECK(tp_rank >= 0 && tp_rank < tp_world_size,
                "tp_rank must be in [0, ", tp_world_size, "), got ", tp_rank);
    TORCH_CHECK(!has_pad_msk || has_sg_src, "seq_pad_mask requires seq_gather_src");
    TORCH_CHECK(!has_out_msk || has_sg_dst, "seq_out_zero_mask requires seq_gather_dst");

    const void *tp_ptrs_dev = nullptr;
    void *tp_epoch_dev = nullptr;
    if (has_tp) {
        TORCH_CHECK(tp_peer_sym_ptrs.has_value() && tp_peer_sym_ptrs.value().defined(),
                    "tp_world_size > 1 requires tp_peer_sym_ptrs");
        TORCH_CHECK(tp_epoch.has_value() && tp_epoch.value().defined(),
                    "tp_world_size > 1 requires tp_epoch");
        const auto &tp_p = tp_peer_sym_ptrs.value();
        const auto &tp_e = tp_epoch.value();
        check_same_npu(tp_p, device, "tp_peer_sym_ptrs");
        check_same_npu(tp_e, device, "tp_epoch");
        check_no_grad_if_enabled(tp_e, "tp_epoch");
        check_dtype(tp_p, at::kLong, "tp_peer_sym_ptrs");
        check_dtype(tp_e, at::kLong, "tp_epoch");
        check_nd_format(tp_p, "tp_peer_sym_ptrs");
        check_nd_format(tp_e, "tp_epoch");
        TORCH_CHECK(tp_p.dim() == 1 && tp_p.is_contiguous() && tp_p.size(0) == tp_world_size,
                    "tp_peer_sym_ptrs must be contiguous 1D INT64 [tp_world_size=", tp_world_size,
                    "], got shape=", tp_p.sizes());
        TORCH_CHECK(tp_e.is_contiguous() && tp_e.numel() >= 1,
                    "tp_epoch must be contiguous INT64 with numel >= 1, got shape=", tp_e.sizes());
        tp_ptrs_dev = tp_p.data_ptr();
        tp_epoch_dev = tp_e.data_ptr();
    }

    const void *sg_src_ptr = nullptr;
    const void *sg_dst_ptr = nullptr;
    const void *sg_pad_ptr = nullptr;
    const void *sg_out_zero_ptr = nullptr;

    int64_t B = 0;
    int64_t B_in = 0;
    int64_t B_out = 0;
    int64_t B_local = 0;
    int64_t B_out_local = 0;
    int64_t S = 0;
    int64_t H = 0;
    int64_t T_2d = 0;
    bool need_ragged_2d = false;
    if (has_tp) {
        if (!hidden_is_2d) {
            B_local = hidden_states.size(0);
            S = hidden_states.size(1);
            H = hidden_states.size(2);
            if (seq_len_opt.has_value()) {
                TORCH_CHECK(seq_len_opt.value() == S,
                            "seq_len=", seq_len_opt.value(), " does not match hidden_states.size(1)=", S);
            }
        } else {
            T_2d = hidden_states.size(0);
            H = hidden_states.size(1);
            if (seq_len_opt.has_value()) {
                S = seq_len_opt.value();
                TORCH_CHECK(S > 0 && S <= static_cast<int64_t>(megakda::MAX_S) && (T_2d % S) == 0,
                            "2D local hidden_states rows T_local=", T_2d, " must be divisible by seq_len=", S);
                B_local = T_2d / S;
            } else if (has_sg_src) {
                const int64_t b_tmp = seq_gather_src.value().size(0);
                if (b_tmp > 0 && T_2d > 0 && ((T_2d * tp_world_size) % b_tmp) == 0 &&
                    ((T_2d * tp_world_size) / b_tmp) <= static_cast<int64_t>(megakda::MAX_S)) {
                    S = (T_2d * tp_world_size) / b_tmp;
                    TORCH_CHECK((T_2d % S) == 0, "T_local must be divisible by inferred seq_len=", S);
                    B_local = T_2d / S;
                } else if (T_2d == 0) {
                    S = 1;
                    B_local = 0;
                } else {
                    TORCH_CHECK(false, "2D local hidden_states [T_local=", T_2d, ", H] in TP mode requires explicit seq_len=S");
                }
            } else {
                const int64_t b_tmp = (T_2d == 0) ? 0 : conv_state_indices.numel();
                TORCH_CHECK((b_tmp % tp_world_size) == 0,
                            "Rank-order TP requires global B=", b_tmp, " divisible by tp_world_size=", tp_world_size);
                B_local = b_tmp / tp_world_size;
                if (B_local > 0 && T_2d > 0 && (T_2d % B_local) == 0 && (T_2d / B_local) <= static_cast<int64_t>(megakda::MAX_S)) {
                    S = T_2d / B_local;
                } else if (B_local == 0 || T_2d == 0) {
                    S = 1;
                } else {
                    TORCH_CHECK(false, "2D local hidden_states [T_local=", T_2d, ", H] with B_local=", B_local,
                                " requires explicit seq_len=S");
                }
            }
        }
        B_in = B_local;  // Local sequence count for local hidden_states_scale validation
        if (has_sg_src) {
            const auto &sgs = seq_gather_src.value();
            check_same_npu(sgs, device, "seq_gather_src");
            check_dtype_2(sgs, at::kInt, at::kLong, "seq_gather_src");
            check_nd_format(sgs, "seq_gather_src");
            TORCH_CHECK(sgs.dim() == 1 && sgs.is_contiguous(),
                        "seq_gather_src must be contiguous 1D INT32/INT64 [B], got shape=", sgs.sizes());
            sg_src_ptr = sgs.data_ptr();
            B = sgs.size(0);
            if (sgs.scalar_type() == at::kLong) {
                idx_i64_mask |= megakda::MKDA_I64_SEQ_GATHER_SRC;
            }
            if (has_pad_msk) {
                const auto &pm = seq_pad_mask.value();
                check_same_npu(pm, device, "seq_pad_mask");
                check_dtype_2(pm, at::kBool, at::kByte, "seq_pad_mask");
                check_nd_format(pm, "seq_pad_mask");
                TORCH_CHECK(pm.dim() == 1 && pm.is_contiguous() && pm.size(0) == B,
                            "seq_pad_mask must be contiguous 1D BOOL/UINT8 [B=", B, "], got shape=", pm.sizes());
                sg_pad_ptr = pm.data_ptr();
            }
        } else {
            B = tp_world_size * B_local;
        }
        if (has_qstart) {
            TORCH_CHECK(static_cast<int64_t>(qstart_b) <= B,
                        "query_start_loc length-1 (", qstart_b, ") exceeds global B=", B);
        }
        if (has_sg_dst) {
            const auto &sgd = seq_gather_dst.value();
            check_same_npu(sgd, device, "seq_gather_dst");
            check_dtype_2(sgd, at::kInt, at::kLong, "seq_gather_dst");
            check_nd_format(sgd, "seq_gather_dst");
            TORCH_CHECK(sgd.dim() == 1 && sgd.is_contiguous(),
                        "seq_gather_dst must be contiguous 1D INT32/INT64 [B_out_global], got shape=", sgd.sizes());
            TORCH_CHECK((sgd.size(0) % tp_world_size) == 0,
                        "seq_gather_dst length (", sgd.size(0), ") must be divisible by tp_world_size=", tp_world_size);
            sg_dst_ptr = sgd.data_ptr();
            B_out = sgd.size(0);
            B_out_local = B_out / tp_world_size;
            if (sgd.scalar_type() == at::kLong) {
                idx_i64_mask |= megakda::MKDA_I64_SEQ_GATHER_DST;
            }
            if (has_out_msk) {
                const auto &om = seq_out_zero_mask.value();
                check_same_npu(om, device, "seq_out_zero_mask");
                check_dtype_2(om, at::kBool, at::kByte, "seq_out_zero_mask");
                check_nd_format(om, "seq_out_zero_mask");
                TORCH_CHECK(om.dim() == 1 && om.is_contiguous() && om.size(0) == B_out,
                            "seq_out_zero_mask must be contiguous 1D BOOL/UINT8 [B_out=", B_out, "], got shape=", om.sizes());
                sg_out_zero_ptr = om.data_ptr();
            }
        } else {
            TORCH_CHECK(B == tp_world_size * B_local,
                        "Rank-order TP (seq_gather_dst=None) requires global B == tp_world_size * B_local (",
                        tp_world_size * B_local, "), got B=", B);
            B_out = B;
            B_out_local = B_local;
        }
    } else if (has_sg_src) {
        const auto &sgs = seq_gather_src.value();
        check_same_npu(sgs, device, "seq_gather_src");
        check_dtype_2(sgs, at::kInt, at::kLong, "seq_gather_src");
        check_nd_format(sgs, "seq_gather_src");
        TORCH_CHECK(sgs.dim() == 1 && sgs.is_contiguous(),
                    "seq_gather_src must be contiguous 1D INT32/INT64 [B], got shape=", sgs.sizes());
        sg_src_ptr = sgs.data_ptr();
        B = sgs.size(0);
        if (sgs.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_SEQ_GATHER_SRC;
        }
        if (has_pad_msk) {
            const auto &pm = seq_pad_mask.value();
            check_same_npu(pm, device, "seq_pad_mask");
            check_dtype_2(pm, at::kBool, at::kByte, "seq_pad_mask");
            check_nd_format(pm, "seq_pad_mask");
            TORCH_CHECK(pm.dim() == 1 && pm.is_contiguous() && pm.size(0) == B,
                        "seq_pad_mask must be contiguous 1D BOOL/UINT8 [B=", B, "], got shape=", pm.sizes());
            sg_pad_ptr = pm.data_ptr();
        }
        if (!hidden_is_2d) {
            B_in = hidden_states.size(0);
            S = hidden_states.size(1);
            H = hidden_states.size(2);
            if (seq_len_opt.has_value()) {
                TORCH_CHECK(seq_len_opt.value() == S,
                            "seq_len=", seq_len_opt.value(), " does not match hidden_states.size(1)=", S);
            }
        } else {
            T_2d = hidden_states.size(0);
            H = hidden_states.size(1);
            if (seq_len_opt.has_value()) {
                S = seq_len_opt.value();
                TORCH_CHECK(S > 0 && S <= static_cast<int64_t>(megakda::MAX_S) && (T_2d % S) == 0,
                            "2D hidden_states rows T=", T_2d, " must be divisible by seq_len=", S);
                B_in = T_2d / S;
            } else if (B > 0 && T_2d > 0 && (T_2d % B) == 0 && (T_2d / B) <= static_cast<int64_t>(megakda::MAX_S)) {
                S = T_2d / B;
                B_in = B;
            } else if (T_2d == 0) {
                S = 1;
                B_in = 0;
            } else {
                TORCH_CHECK(false,
                            "2D hidden_states [T=", T_2d, ", H] with seq_gather_src [B=", B,
                            "] requires explicit seq_len=S");
            }
        }
        if (has_qstart) {
            TORCH_CHECK(static_cast<int64_t>(qstart_b) <= B,
                        "query_start_loc length-1 (", qstart_b, ") exceeds B=", B);
        }
    } else if (!hidden_is_2d) {
        B = hidden_states.size(0);
        B_in = B;
        S = hidden_states.size(1);
        H = hidden_states.size(2);
        if (seq_len_opt.has_value()) {
            TORCH_CHECK(seq_len_opt.value() == S,
                        "seq_len=", seq_len_opt.value(), " does not match hidden_states.size(1)=", S);
        }
        if (has_qstart) {
            TORCH_CHECK(static_cast<int64_t>(qstart_b) <= B,
                        "query_start_loc length-1 (", qstart_b, ") exceeds B=", B);
        }
    } else {
        T_2d = hidden_states.size(0);
        H = hidden_states.size(1);
        if (has_qstart) {
            B = static_cast<int64_t>(qstart_b);
            need_ragged_2d = true;
        } else {
            B = (T_2d == 0) ? 0 : conv_state_indices.numel();
        }
        B_in = B;
        if (seq_len_opt.has_value()) {
            S = seq_len_opt.value();
        } else if (B > 0 && T_2d > 0 && (T_2d % B) == 0 && (T_2d / B) <= static_cast<int64_t>(megakda::MAX_S)) {
            S = T_2d / B;
        } else if (B == 0 || T_2d == 0) {
            S = 1;
        } else {
            TORCH_CHECK(false,
                        "2D hidden_states [T=", T_2d, ", H] with B=", B,
                        " requires explicit seq_len=S (max tokens per request)");
        }
        if (!has_qstart) {
            TORCH_CHECK(T_2d == B * S,
                        "2D hidden_states without query_start_loc must have T == B * S (", B * S, "), got T=", T_2d);
        }
    }
    if (!has_tp) {
    if (has_sg_dst) {
        const auto &sgd = seq_gather_dst.value();
        check_same_npu(sgd, device, "seq_gather_dst");
        check_dtype_2(sgd, at::kInt, at::kLong, "seq_gather_dst");
        check_nd_format(sgd, "seq_gather_dst");
        TORCH_CHECK(sgd.dim() == 1 && sgd.is_contiguous(),
                    "seq_gather_dst must be contiguous 1D INT32/INT64 [B_out], got shape=", sgd.sizes());
        sg_dst_ptr = sgd.data_ptr();
        B_out = sgd.size(0);
        if (sgd.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_SEQ_GATHER_DST;
        }
        if (has_out_msk) {
            const auto &om = seq_out_zero_mask.value();
            check_same_npu(om, device, "seq_out_zero_mask");
            check_dtype_2(om, at::kBool, at::kByte, "seq_out_zero_mask");
            check_nd_format(om, "seq_out_zero_mask");
            TORCH_CHECK(om.dim() == 1 && om.is_contiguous() && om.size(0) == B_out,
                        "seq_out_zero_mask must be contiguous 1D BOOL/UINT8 [B_out=", B_out, "], got shape=", om.sizes());
            sg_out_zero_ptr = om.data_ptr();
        }
    } else {
        B_out = B;
    }
    B_out_local = B_out;
    }
    TORCH_CHECK(B >= 0 && B <= (1LL << 24) && B_in >= 0 && B_in <= (1LL << 24) &&
                    B_out >= 0 && B_out <= (1LL << 24) &&
                    S > 0 && S <= static_cast<int64_t>(megakda::MAX_S),
                "Unsupported B=", B, " B_in=", B_in, " B_out=", B_out, " or S=", S, " (max S=", megakda::MAX_S, ")");
    TORCH_CHECK(H > 0 && (H % 128) == 0, "H must be a multiple of 128, got ", H);

    const void *hidden_scale_ptr = nullptr;
    if (hidden_is_prequant_fp8) {
        const auto &hsc = hidden_states_scale.value();
        check_same_npu(hsc, device, "hidden_states_scale");
        check_no_grad_if_enabled(hsc, "hidden_states_scale");
        check_dtype_2(hsc, at::kByte, at::kFloat8_e8m0fnu, "hidden_states_scale");
        check_nd_format(hsc, "hidden_states_scale");
        check_32b_aligned(hsc, "hidden_states_scale");
        TORCH_CHECK(hsc.is_contiguous(), "hidden_states_scale must be contiguous ND, got strides=", hsc.strides());
        const int64_t h_sc = H / 32;
        bool shape_ok = false;
        if (!hidden_is_2d) {
            shape_ok =
                (hsc.dim() == 3 && hsc.size(0) == B_in && hsc.size(1) == S && hsc.size(2) == h_sc) ||
                (hsc.dim() == 4 && hsc.size(0) == B_in && hsc.size(1) == S && hsc.size(2) == h_sc / 2 && hsc.size(3) == 2) ||
                (hsc.dim() == 2 && hsc.size(0) == B_in * S && hsc.size(1) == h_sc) ||
                (hsc.dim() == 3 && hsc.size(0) == B_in * S && hsc.size(1) == h_sc / 2 && hsc.size(2) == 2);
        } else {
            shape_ok =
                (hsc.dim() == 2 && hsc.size(0) == T_2d && hsc.size(1) == h_sc) ||
                (hsc.dim() == 3 && hsc.size(0) == T_2d && hsc.size(1) == h_sc / 2 && hsc.size(2) == 2);
        }
        TORCH_CHECK(shape_ok, "hidden_states_scale shape ", hsc.sizes(),
                    " does not match hidden_states shape ", hidden_states.sizes());
        hidden_scale_ptr = hsc.data_ptr();
    }

    // Validate optional multi-head-group range [head_start, head_end)
    const bool has_head_range = head_start_opt.has_value() || head_end_opt.has_value();
    TORCH_CHECK(head_start_opt.has_value() == head_end_opt.has_value(),
                "head_start and head_end must be both provided or both None");
    int64_t head_start = 0;
    int64_t head_end = 0;
    if (has_head_range) {
        head_start = head_start_opt.value();
        head_end = head_end_opt.value();
        TORCH_CHECK(head_start >= 0 && head_end > head_start,
                    "head_start/head_end must satisfy 0 <= head_start < head_end, got [",
                    head_start, ", ", head_end, ")");
    }

    // Accept SGLang 1D [N] or 4D [1, 1, N, 1] contiguous FP32/BF16 A_log (pre-sliced OR full [N_total])
    check_dtype_2(A_log, at::kFloat, at::kBFloat16, "A_log");
    const bool a_log_is_bf16 = (A_log.scalar_type() == at::kBFloat16);
    TORCH_CHECK(A_log.dim() >= 1 && A_log.is_contiguous(),
                "A_log must be contiguous FP32/BF16 (e.g. [N] or [1, 1, N, 1]), got shape=", A_log.sizes());
    const int64_t N = has_head_range ? (head_end - head_start) : A_log.numel();
    const int64_t P = N * static_cast<int64_t>(megakda::HEAD_DIM);
    TORCH_CHECK(N > 0 && N <= static_cast<int64_t>(megakda::MAX_N),
                "Active head count N must be in [1, ", megakda::MAX_N, "], got ", N);
    int64_t a_log_head_offset = 0;
    if (has_head_range && A_log.numel() >= head_end) {
        a_log_head_offset = head_start;
    } else {
        TORCH_CHECK(A_log.numel() == N,
                    "A_log numel must equal active N=", N,
                    (has_head_range ? " or >= head_end" : ""), ", got ", A_log.numel());
    }
    const void *a_log_ptr = static_cast<const uint8_t *>(A_log.data_ptr()) +
                            static_cast<size_t>(a_log_head_offset) * (a_log_is_bf16 ? 2u : 4u);

    // Auto-detect Full-ND vs FRACTAL_NZ projection weights (zero conversion overhead!)
    const bool weight_nd = is_nd_format(qkv_projection_weight);
    TORCH_CHECK(weight_nd || is_nz_format(qkv_projection_weight),
                "qkv_projection_weight must be ND or FRACTAL_NZ format");
    check_weight_format(qkv_projection_weight, weight_nd, "qkv_projection_weight");
    check_weight_format(decay_projection_a_weight, weight_nd, "decay_projection_a_weight");
    check_weight_format(beta_projection_weight, weight_nd, "beta_projection_weight");

    bool fb_is_nd = weight_nd;
    if (weight_mxfp8) {
        fb_is_nd = is_nd_format(decay_projection_b_weight);
        TORCH_CHECK(fb_is_nd || is_nz_format(decay_projection_b_weight),
                    "decay_projection_b_weight must be ND or FRACTAL_NZ format (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(decay_projection_b_weight)), ")");
        if (fb_is_nd) {
            TORCH_CHECK(decay_projection_b_weight.is_contiguous(),
                        "decay_projection_b_weight must be contiguous when using ND format");
        }
        check_32b_aligned(decay_projection_b_weight, "decay_projection_b_weight");
    } else {
        check_weight_format(decay_projection_b_weight, weight_nd, "decay_projection_b_weight");
    }

    const at::ScalarType main_w_dtype = weight_mxfp8 ? at::kFloat8_e4m3fn : at::kBFloat16;
    check_dtype(qkv_projection_weight, main_w_dtype, "qkv_projection_weight");
    TORCH_CHECK(qkv_projection_weight.dim() == 2 && qkv_projection_weight.size(1) == H &&
                    (qkv_projection_weight.size(0) % (3 * 128)) == 0,
                "qkv_projection_weight must be [3*P_qkv, H], got ", qkv_projection_weight.sizes());
    const int64_t qkv_n = qkv_projection_weight.size(0) / (3 * 128);
    uint32_t qkv_n_total = static_cast<uint32_t>(N);
    uint32_t qkv_head_offset = 0u;
    if (has_head_range && qkv_n >= head_end) {
        qkv_n_total = static_cast<uint32_t>(qkv_n);
        qkv_head_offset = static_cast<uint32_t>(head_start);
    } else {
        TORCH_CHECK(qkv_n == N,
                    "qkv_projection_weight must be [3*P, H] ([", 3 * P, ", ", H, "])",
                    (has_head_range ? " or full [3*P_total, H] with N_total >= head_end" : ""),
                    ", got ", qkv_projection_weight.sizes());
    }

    check_dtype(decay_projection_a_weight, main_w_dtype, "decay_projection_a_weight");
    TORCH_CHECK(decay_projection_a_weight.dim() == 2 &&
                    decay_projection_a_weight.size(0) == 128 && decay_projection_a_weight.size(1) == H,
                "decay_projection_a_weight must be [128, H] ([128, ", H, "]), got ", decay_projection_a_weight.sizes());

    check_dtype(decay_projection_b_weight, at::kBFloat16, "decay_projection_b_weight");
    TORCH_CHECK(decay_projection_b_weight.dim() == 2 && decay_projection_b_weight.size(1) == 128 &&
                    (decay_projection_b_weight.size(0) % 128) == 0,
                "decay_projection_b_weight must be [P_fb, 128], got ", decay_projection_b_weight.sizes());
    const int64_t fb_n = decay_projection_b_weight.size(0) / 128;
    uint32_t w_fb_n_total = static_cast<uint32_t>(N);
    uint32_t w_fb_head_offset = 0u;
    if (has_head_range && fb_n >= head_end) {
        w_fb_n_total = static_cast<uint32_t>(fb_n);
        w_fb_head_offset = static_cast<uint32_t>(head_start);
    } else {
        TORCH_CHECK(fb_n == N,
                    "decay_projection_b_weight must be [P, 128] ([", P, ", 128])",
                    (has_head_range ? " or full [P_total, 128] with N_total >= head_end" : ""),
                    ", got ", decay_projection_b_weight.sizes());
    }

    check_dtype(beta_projection_weight, main_w_dtype, "beta_projection_weight");
    TORCH_CHECK(beta_projection_weight.dim() == 2 && beta_projection_weight.size(1) == H,
                "beta_projection_weight must be [N_beta, H], got ", beta_projection_weight.sizes());
    const int64_t beta_n = beta_projection_weight.size(0);
    const void *w_beta_ptr = beta_projection_weight.data_ptr();
    uint32_t w_beta_n_pad_total = megakda::mkda_ceil_align(static_cast<uint32_t>(N), megakda::FRACTAL_W);
    uint32_t w_beta_head_offset = 0u;
    if (has_head_range && beta_n >= head_end) {
        if (weight_mxfp8) {
            if (!weight_nd) {
                TORCH_CHECK((head_start % 16) == 0 || beta_n == N,
                            "FRACTAL_NZ full beta_projection_weight slicing requires head_start % 16 == 0 (got head_start=",
                            head_start, "); pass ND weights or pre-sliced [N, H] NZ beta_projection_weight");
            }
            w_beta_n_pad_total = megakda::mkda_ceil_align(static_cast<uint32_t>(beta_n), megakda::FRACTAL_W);
            w_beta_head_offset = static_cast<uint32_t>(head_start);
        } else if (weight_nd) {
            w_beta_ptr = static_cast<const uint8_t *>(beta_projection_weight.data_ptr()) +
                         static_cast<size_t>(head_start) * static_cast<size_t>(H) * 2u;
        } else {
            TORCH_CHECK((head_start % 16) == 0 || beta_n == N,
                        "FRACTAL_NZ full beta_projection_weight slicing requires head_start % 16 == 0 (got head_start=",
                        head_start, "); pass ND weights or pre-sliced [N, H] NZ beta_projection_weight");
            w_beta_n_pad_total = megakda::mkda_ceil_align(static_cast<uint32_t>(beta_n), megakda::FRACTAL_W);
            w_beta_head_offset = static_cast<uint32_t>(head_start);
        }
    } else {
        TORCH_CHECK(beta_n == N,
                    "beta_projection_weight must be [N, H] ([", N, ", ", H, "])",
                    (has_head_range ? " or full [N_total, H] with N_total >= head_end" : ""),
                    ", got ", beta_projection_weight.sizes());
    }

    check_dtype(output_projection_weight, main_w_dtype, "output_projection_weight");
    TORCH_CHECK(output_projection_weight.dim() == 2 && output_projection_weight.size(0) == H &&
                    (output_projection_weight.size(1) % 128) == 0,
                "output_projection_weight must be [H, P_o], got ", output_projection_weight.sizes());
    const int64_t wo_n = output_projection_weight.size(1) / 128;
    const void *w_o_ptr = output_projection_weight.data_ptr();
    uint32_t w_o_k_stride = static_cast<uint32_t>(P);
    uint32_t w_o_k_offset = 0u;
    if (weight_mxfp8) {
        check_weight_format(output_projection_weight, weight_nd, "output_projection_weight");
        w_o_k_stride = static_cast<uint32_t>(output_projection_weight.size(1));
        if (has_head_range && wo_n >= head_end) {
            w_o_k_offset = static_cast<uint32_t>(head_start * 128);
        } else {
            TORCH_CHECK(wo_n == N,
                        "output_projection_weight must be [H, P] ([", H, ", ", P, "])",
                        (has_head_range ? " or full [H, P_total] with N_total >= head_end" : ""),
                        ", got ", output_projection_weight.sizes());
        }
    } else if (weight_nd) {
        TORCH_CHECK(is_nd_format(output_projection_weight),
                    "output_projection_weight must be ND format to match qkv_projection_weight (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(output_projection_weight)), ")");
        check_32b_aligned(output_projection_weight, "output_projection_weight");
        TORCH_CHECK(output_projection_weight.stride(1) == 1 &&
                        output_projection_weight.stride(0) >= output_projection_weight.size(1) &&
                        (output_projection_weight.stride(0) % 16) == 0,
                    "output_projection_weight ND inner dim must be contiguous and row stride(0) >= size(1) & 32B-aligned, got strides=",
                    output_projection_weight.strides());
        w_o_k_stride = static_cast<uint32_t>(output_projection_weight.stride(0));
        if (has_head_range && wo_n >= head_end) {
            w_o_ptr = static_cast<const uint8_t *>(output_projection_weight.data_ptr()) +
                      static_cast<size_t>(head_start) * 128u * 2u;
        } else {
            TORCH_CHECK(wo_n == N,
                        "output_projection_weight must be [H, P] ([", H, ", ", P, "])",
                        (has_head_range ? " or full [H, P_total] with N_total >= head_end" : ""),
                        ", got ", output_projection_weight.sizes());
        }
    } else {
        check_weight_format(output_projection_weight, false, "output_projection_weight");
        if (has_head_range && wo_n >= head_end) {
            w_o_ptr = static_cast<const uint8_t *>(output_projection_weight.data_ptr()) +
                      static_cast<size_t>(head_start) * 128u * static_cast<size_t>(H) * 2u;
        } else {
            TORCH_CHECK(wo_n == N,
                        "output_projection_weight must be [H, P] ([", H, ", ", P, "])",
                        (has_head_range ? " or full [H, P_total] with N_total >= head_end" : ""),
                        ", got ", output_projection_weight.sizes());
        }
    }

    const void *w_qkv_scale_ptr  = nullptr;
    const void *w_fa_scale_ptr   = nullptr;
    const void *w_beta_scale_ptr = nullptr;
    const void *w_o_scale_ptr    = nullptr;
    const void *w_ga_scale_ptr   = nullptr;
    if (weight_mxfp8) {
        check_mx_scale_tensor(qkv_projection_weight_scale.value(), qkv_projection_weight.size(0), H, device,
                              "qkv_projection_weight_scale");
        check_mx_scale_tensor(decay_projection_a_weight_scale.value(), 128, H, device,
                              "decay_projection_a_weight_scale");
        check_mx_scale_tensor(beta_projection_weight_scale.value(), beta_projection_weight.size(0), H, device,
                              "beta_projection_weight_scale");
        check_mx_scale_tensor(output_projection_weight_scale.value(), H, output_projection_weight.size(1), device,
                              "output_projection_weight_scale");
        w_qkv_scale_ptr  = qkv_projection_weight_scale.value().data_ptr();
        w_fa_scale_ptr   = decay_projection_a_weight_scale.value().data_ptr();
        w_beta_scale_ptr = beta_projection_weight_scale.value().data_ptr();
        w_o_scale_ptr    = output_projection_weight_scale.value().data_ptr();
    }

    check_dtype_2(output_norm_weight, at::kFloat, at::kBFloat16, "output_norm_weight");
    const bool norm_weight_is_bf16 = (output_norm_weight.scalar_type() == at::kBFloat16);
    TORCH_CHECK(output_norm_weight.is_contiguous() && output_norm_weight.numel() == 128,
                "output_norm_weight must be contiguous FP32/BF16 [128], got shape=", output_norm_weight.sizes());
    check_nd_format(output_norm_weight, "output_norm_weight");
    check_32b_aligned(output_norm_weight, "output_norm_weight");
    check_nd_format(A_log, "A_log");

    // Accept SGLang 1D [N*128], 2D [N, 128], or 4D [1, 1, N, 128] contiguous FP32/BF16 dt_bias (pre-sliced OR full)
    check_dtype_2(dt_bias, at::kFloat, at::kBFloat16, "dt_bias");
    const bool dt_bias_is_bf16 = (dt_bias.scalar_type() == at::kBFloat16);
    TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.dim() >= 1 && (dt_bias.numel() % 128) == 0,
                "dt_bias must be contiguous FP32/BF16 with multiple of 128 elements, got shape=", dt_bias.sizes());
    const int64_t dt_n = dt_bias.numel() / 128;
    int64_t dt_head_offset = 0;
    if (has_head_range && dt_n >= head_end) {
        dt_head_offset = head_start;
    } else {
        TORCH_CHECK(dt_n == N,
                    "dt_bias must have N*128 elements (N=", N,
                    (has_head_range ? " or >= head_end*128" : ""), "), got shape=", dt_bias.sizes());
    }
    check_nd_format(dt_bias, "dt_bias");
    check_32b_aligned(dt_bias, "dt_bias");
    const void *dt_bias_ptr = static_cast<const uint8_t *>(dt_bias.data_ptr()) +
                              static_cast<size_t>(dt_head_offset) * 128u * (dt_bias_is_bf16 ? 2u : 4u);

    // Validate conv1d_weight layout directly (ZERO host copy/repack, BF16 or FP32, including raw [3*P,1,4] & strided [3,N,4,128]!)
    check_dtype_2(conv1d_weight, at::kBFloat16, at::kFloat, "conv1d_weight");
    const bool conv_weight_is_fp32 = (conv1d_weight.scalar_type() == at::kFloat);
    const int64_t conv_w_align_elems = conv_weight_is_fp32 ? 8 : 16;  // 32B alignment
    check_nd_format(conv1d_weight, "conv1d_weight");
    check_32b_aligned(conv1d_weight, "conv1d_weight");
    uint32_t conv_layout = megakda::CONV_LAYOUT_3_N_4_D;
    uint32_t conv_head_offset = 0u;
    uint64_t conv_branch_stride_elems = static_cast<uint64_t>(4 * P);
    auto accept_conv_heads = [&](int64_t M, uint32_t &out_head_off) -> bool {
        if (has_head_range && M >= head_end) {
            out_head_off = static_cast<uint32_t>(head_start);
            return true;
        }
        if (M == N) {
            out_head_off = 0u;
            return true;
        }
        return false;
    };
    if (conv1d_weight.dim() == 4 && conv1d_weight.size(0) == 3 &&
        conv1d_weight.size(2) == 4 && conv1d_weight.size(3) == 128 &&
        accept_conv_heads(conv1d_weight.size(1), conv_head_offset)) {
        const int64_t M = conv1d_weight.size(1);
        const int64_t s0 = conv1d_weight.stride(0);
        const int64_t s1 = conv1d_weight.stride(1);
        const int64_t s2 = conv1d_weight.stride(2);
        const int64_t s3 = conv1d_weight.stride(3);
        TORCH_CHECK(s0 >= 4 * M * 128 && (s0 % conv_w_align_elems) == 0 && (M == 1 || s1 == 512),
                    "conv1d_weight [3, M, 4, 128] requires stride(0) >= 512*M (32B-aligned) and stride(1) == 512, got strides=",
                    conv1d_weight.strides());
        if (s2 == 128 && s3 == 1) {
            conv_layout = megakda::CONV_LAYOUT_3_N_4_D;
        } else if (s2 == 1 && s3 == 4) {
            conv_layout = megakda::CONV_LAYOUT_3_N_D_4;
        } else {
            TORCH_CHECK(false,
                        "conv1d_weight [3, M, 4, 128] inner strides (s2, s3) must be (128, 1) [contiguous] or (1, 4) [strided raw view], got strides=",
                        conv1d_weight.strides());
        }
        conv_branch_stride_elems = static_cast<uint64_t>(s0);
    } else if (conv1d_weight.dim() == 4 && conv1d_weight.size(0) == 3 &&
               conv1d_weight.size(2) == 128 && conv1d_weight.size(3) == 4 &&
               accept_conv_heads(conv1d_weight.size(1), conv_head_offset)) {
        const int64_t M = conv1d_weight.size(1);
        const int64_t s0 = conv1d_weight.stride(0);
        const int64_t s1 = conv1d_weight.stride(1);
        const int64_t s2 = conv1d_weight.stride(2);
        const int64_t s3 = conv1d_weight.stride(3);
        TORCH_CHECK(s0 >= 4 * M * 128 && (s0 % conv_w_align_elems) == 0 && (M == 1 || s1 == 512) && s2 == 4 && s3 == 1,
                    "conv1d_weight [3, M, 128, 4] requires strides (s0>=512*M 32B-aligned, 512, 4, 1), got strides=",
                    conv1d_weight.strides());
        conv_layout = megakda::CONV_LAYOUT_3_N_D_4;
        conv_branch_stride_elems = static_cast<uint64_t>(s0);
    } else if (conv1d_weight.dim() == 3 && conv1d_weight.size(1) == 1 && conv1d_weight.size(2) == 4 &&
               (conv1d_weight.size(0) % (3 * 128)) == 0 &&
               accept_conv_heads(conv1d_weight.size(0) / (3 * 128), conv_head_offset)) {
        const int64_t M = conv1d_weight.size(0) / (3 * 128);
        TORCH_CHECK(conv1d_weight.stride(0) == 4 && conv1d_weight.stride(2) == 1,
                    "conv1d_weight [3*P, 1, 4] must be contiguous (stride (4, *, 1)), got strides=",
                    conv1d_weight.strides());
        conv_layout = megakda::CONV_LAYOUT_3_N_D_4;
        conv_branch_stride_elems = static_cast<uint64_t>(4 * M * 128);
    } else if (conv1d_weight.dim() == 2 && conv1d_weight.size(1) == 4 &&
               (conv1d_weight.size(0) % (3 * 128)) == 0 &&
               accept_conv_heads(conv1d_weight.size(0) / (3 * 128), conv_head_offset)) {
        const int64_t M = conv1d_weight.size(0) / (3 * 128);
        TORCH_CHECK(conv1d_weight.stride(0) == 4 && conv1d_weight.stride(1) == 1,
                    "conv1d_weight [3*P, 4] must be contiguous (stride (4, 1)), got strides=",
                    conv1d_weight.strides());
        conv_layout = megakda::CONV_LAYOUT_3_N_D_4;
        conv_branch_stride_elems = static_cast<uint64_t>(4 * M * 128);
    } else if (conv1d_weight.dim() == 2 && conv1d_weight.size(0) == 4 &&
               (conv1d_weight.size(1) % (3 * 128)) == 0 &&
               accept_conv_heads(conv1d_weight.size(1) / (3 * 128), conv_head_offset)) {
        const int64_t M = conv1d_weight.size(1) / (3 * 128);
        if (conv1d_weight.is_contiguous()) {
            conv_layout = megakda::CONV_LAYOUT_4_3P;
            conv_branch_stride_elems = static_cast<uint64_t>(M * 128);
        } else if (conv1d_weight.stride(0) == 1 && conv1d_weight.stride(1) == 4) {
            conv_layout = megakda::CONV_LAYOUT_3_N_D_4;
            conv_branch_stride_elems = static_cast<uint64_t>(4 * M * 128);
        } else {
            TORCH_CHECK(false,
                        "conv1d_weight [4, 3*P] must be contiguous or transposed raw view with stride (1, 4), got strides=",
                        conv1d_weight.strides());
        }
    } else if (conv1d_weight.dim() == 3 && conv1d_weight.size(0) == 3 && conv1d_weight.size(1) == 4 &&
               conv1d_weight.size(2) == 128) {
        TORCH_CHECK(conv1d_weight.is_contiguous(), "conv1d_weight [3, 4, 128] must be contiguous");
        conv_layout = megakda::CONV_LAYOUT_3_4_D;
        conv_head_offset = 0u;
        conv_branch_stride_elems = 512ull;
    } else {
        TORCH_CHECK(false,
                    "conv1d_weight must have shape [3,N,4,128] (contiguous or stride (4*P,512,1,4)), "
                    "[3*P,1,4], [3*P,4], [3,N,128,4], [4,3*P] (contiguous or stride (1,4)), or [3,4,128], got shape=",
                    conv1d_weight.sizes(), " strides=", conv1d_weight.strides());
    }

    // Validate optional Standard SGLang MambaPool ReplaySSM tensors
    const bool has_rv = replayssm_rawv.has_value() && replayssm_rawv.value().defined();
    const bool has_rk = replayssm_rawk.has_value() && replayssm_rawk.value().defined();
    const bool has_rg = replayssm_g.has_value() && replayssm_g.value().defined();
    const bool has_rb = replayssm_beta.has_value() && replayssm_beta.value().defined();
    const bool has_replay = has_rv || has_rk || has_rg || has_rb;
    uint32_t replay_L = 0u;
    void *rv_ptr = nullptr;
    void *rk_ptr = nullptr;
    void *rg_ptr = nullptr;
    void *rb_ptr = nullptr;
    uint64_t stride_rawv_slot = 0ull;
    uint64_t stride_rawk_slot = 0ull;
    uint64_t stride_g_slot = 0ull;
    uint64_t stride_beta_slot = 0ull;
    const void *ring_idx_ptr = nullptr;
    const void *trk_idx_ptr = nullptr;
    const void *trk_step_ptr = nullptr;
    uint32_t ring_idx_len = 0u;
    uint32_t trk_idx_len = 0u;
    uint32_t ring_pool_size = 0u;

    if (has_replay) {
        TORCH_CHECK(has_rv && has_rk && has_rg && has_rb,
                    "All 4 ReplaySSM tensors (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta) must be provided together");
        const auto &rv = replayssm_rawv.value();
        const auto &rk = replayssm_rawk.value();
        const auto &rg = replayssm_g.value();
        const auto &rb = replayssm_beta.value();
        TORCH_CHECK(is_npu_tensor(rv) && rv.device() == hidden_states.device() &&
                    is_npu_tensor(rk) && rk.device() == hidden_states.device() &&
                    is_npu_tensor(rg) && rg.device() == hidden_states.device() &&
                    is_npu_tensor(rb) && rb.device() == hidden_states.device(),
                    "All ReplaySSM tensors must be on the same NPU device as hidden_states");
        check_nd_format(rv, "replayssm_rawv");
        check_nd_format(rk, "replayssm_rawk");
        check_nd_format(rg, "replayssm_g");
        check_nd_format(rb, "replayssm_beta");
        check_32b_aligned(rv, "replayssm_rawv");
        check_32b_aligned(rk, "replayssm_rawk");
        check_32b_aligned(rg, "replayssm_g");
        check_32b_aligned(rb, "replayssm_beta");
        check_no_grad_if_enabled(rv, "replayssm_rawv");
        check_no_grad_if_enabled(rk, "replayssm_rawk");
        check_no_grad_if_enabled(rg, "replayssm_g");
        check_no_grad_if_enabled(rb, "replayssm_beta");
        check_dtype(rv, at::kBFloat16, "replayssm_rawv");
        check_dtype(rk, at::kBFloat16, "replayssm_rawk");
        check_dtype(rg, at::kFloat, "replayssm_g");
        check_dtype(rb, at::kFloat, "replayssm_beta");
        TORCH_CHECK(rv.dim() == 4 && rv.size(1) == N && rv.size(3) == 128,
                    "replayssm_rawv must have shape [R_ring, N, L, 128], got shape=", rv.sizes());
        const int64_t R_ring = rv.size(0);
        const int64_t L = rv.size(2);
        TORCH_CHECK(L >= S && (L % 8) == 0 && L <= 64,
                    "replayssm cache len L must be a multiple of 8 in [S, 64], got L=", L, " S=", S);
        TORCH_CHECK(rk.dim() == 4 && rk.size(0) == R_ring && rk.size(1) == N && rk.size(2) == L && rk.size(3) == 128,
                    "replayssm_rawk must have shape [R_ring, N, L, 128], got shape=", rk.sizes());
        TORCH_CHECK(rg.dim() == 4 && rg.size(0) == R_ring && rg.size(1) == N && rg.size(2) == L && rg.size(3) == 128,
                    "replayssm_g must have shape [R_ring, N, L, 128], got shape=", rg.sizes());
        TORCH_CHECK(rb.dim() == 3 && rb.size(0) == R_ring && rb.size(1) == N && rb.size(2) == L,
                    "replayssm_beta must have shape [R_ring, N, L], got shape=", rb.sizes());

        // Inner [N, L, 128] / [N, L] must be contiguous; outer slot stride(0) allows zero-copy head-group views (e.g. t[:, h0:h1])!
        const int64_t kvg_inner = N * L * 128;
        const int64_t beta_inner = N * L;
        TORCH_CHECK(rv.stride(3) == 1 && rv.stride(2) == 128 && rv.stride(1) == L * 128,
                    "replayssm_rawv inner [N, L, 128] must be contiguous, got strides=", rv.strides());
        TORCH_CHECK(rk.stride(3) == 1 && rk.stride(2) == 128 && rk.stride(1) == L * 128,
                    "replayssm_rawk inner [N, L, 128] must be contiguous, got strides=", rk.strides());
        TORCH_CHECK(rg.stride(3) == 1 && rg.stride(2) == 128 && rg.stride(1) == L * 128,
                    "replayssm_g inner [N, L, 128] must be contiguous, got strides=", rg.strides());
        TORCH_CHECK(rb.stride(2) == 1 && rb.stride(1) == L,
                    "replayssm_beta inner [N, L] must be contiguous, got strides=", rb.strides());
        TORCH_CHECK(rv.stride(0) >= 0 && (R_ring <= 1 || rv.stride(0) >= kvg_inner) && (rv.stride(0) % 16) == 0,
                    "replayssm_rawv slot stride(0) must be non-overlapping and 32B-aligned, got ", rv.stride(0));
        TORCH_CHECK(rk.stride(0) >= 0 && (R_ring <= 1 || rk.stride(0) >= kvg_inner) && (rk.stride(0) % 16) == 0,
                    "replayssm_rawk slot stride(0) must be non-overlapping and 32B-aligned, got ", rk.stride(0));
        TORCH_CHECK(rg.stride(0) >= 0 && (R_ring <= 1 || rg.stride(0) >= kvg_inner) && (rg.stride(0) % 8) == 0,
                    "replayssm_g slot stride(0) must be non-overlapping and 32B-aligned, got ", rg.stride(0));
        TORCH_CHECK(rb.stride(0) >= 0 && (R_ring <= 1 || rb.stride(0) >= beta_inner) && (rb.stride(0) % 8) == 0,
                    "replayssm_beta slot stride(0) must be non-overlapping and 32B-aligned, got ", rb.stride(0));

        stride_rawv_slot = static_cast<uint64_t>((R_ring <= 1) ? kvg_inner : rv.stride(0));
        stride_rawk_slot = static_cast<uint64_t>((R_ring <= 1) ? kvg_inner : rk.stride(0));
        stride_g_slot    = static_cast<uint64_t>((R_ring <= 1) ? kvg_inner : rg.stride(0));
        stride_beta_slot = static_cast<uint64_t>((R_ring <= 1) ? beta_inner : rb.stride(0));
        replay_L = static_cast<uint32_t>(L);
        ring_pool_size = static_cast<uint32_t>(R_ring);
        rv_ptr = rv.data_ptr();
        rk_ptr = rk.data_ptr();
        rg_ptr = rg.data_ptr();
        rb_ptr = rb.data_ptr();

        if (replayssm_ring_indices.has_value() && replayssm_ring_indices.value().defined()) {
            const auto &ri = replayssm_ring_indices.value();
            check_same_npu(ri, device, "replayssm_ring_indices");
            check_dtype_2(ri, at::kInt, at::kLong, "replayssm_ring_indices");
            TORCH_CHECK(ri.is_contiguous() && ri.numel() <= B,
                        "replayssm_ring_indices must be contiguous INT32/INT64 [<=B], got shape=", ri.sizes());
            ring_idx_ptr = ri.data_ptr();
            ring_idx_len = static_cast<uint32_t>(ri.numel());
            if (ri.scalar_type() == at::kLong) {
                idx_i64_mask |= megakda::MKDA_I64_RING_IDX;
            }
        }
        const bool has_ti = replayssm_track_indices.has_value() && replayssm_track_indices.value().defined();
        const bool has_ts = replayssm_steps_to_track.has_value() && replayssm_steps_to_track.value().defined();
        TORCH_CHECK(has_ti == has_ts,
                    "replayssm_track_indices and replayssm_steps_to_track must be both provided or both None");
        if (has_ti) {
            const auto &ti = replayssm_track_indices.value();
            const auto &ts = replayssm_steps_to_track.value();
            check_same_npu(ti, device, "replayssm_track_indices");
            check_same_npu(ts, device, "replayssm_steps_to_track");
            check_dtype_2(ti, at::kInt, at::kLong, "replayssm_track_indices");
            check_dtype_2(ts, at::kInt, at::kLong, "replayssm_steps_to_track");
            TORCH_CHECK(ti.is_contiguous() && ti.numel() <= B,
                        "replayssm_track_indices must be contiguous INT32/INT64 [<=B], got shape=", ti.sizes());
            TORCH_CHECK(ts.is_contiguous() && ts.numel() == ti.numel(),
                        "replayssm_steps_to_track must be contiguous INT32/INT64 matching replayssm_track_indices, got shape=", ts.sizes());
            trk_idx_ptr = ti.data_ptr();
            trk_step_ptr = ts.data_ptr();
            trk_idx_len = static_cast<uint32_t>(ti.numel());
            if (ti.scalar_type() == at::kLong) {
                idx_i64_mask |= megakda::MKDA_I64_TRACK_IDX;
            }
            if (ts.scalar_type() == at::kLong) {
                idx_i64_mask |= megakda::MKDA_I64_TRACK_STEP;
            }
        }
    } else {
        const bool has_ring_opt = replayssm_ring_indices.has_value() && replayssm_ring_indices.value().defined();
        const bool has_ti_opt = replayssm_track_indices.has_value() && replayssm_track_indices.value().defined();
        const bool has_ts_opt = replayssm_steps_to_track.has_value() && replayssm_steps_to_track.value().defined();
        TORCH_CHECK(!has_ring_opt && !has_ti_opt && !has_ts_opt,
                    "replayssm_ring_indices / replayssm_track_indices / replayssm_steps_to_track require ReplaySSM cache tensors");
    }

    // Validate conv_state & recurrent_state (decoupled BF16/FP32/FP16 dtypes + zero-copy strided outer slot & multi-head-group!)
    check_dtype_3(conv_state, at::kBFloat16, at::kFloat, at::kHalf, "conv_state");
    const uint32_t conv_state_dtype_code =
        (conv_state.scalar_type() == at::kFloat) ? 1u :
        ((conv_state.scalar_type() == at::kHalf) ? 2u : 0u);
    const bool conv_state_is_fp32 = (conv_state_dtype_code == 1u);
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) >= S + 2 && (conv_state.size(2) % (3 * 128)) == 0,
                "conv_state must have shape [C, L>=S+2, 3*P_cs], got shape=", conv_state.sizes());
    const int64_t conv_cs_n = conv_state.size(2) / (3 * 128);
    uint32_t conv_state_n_total = static_cast<uint32_t>(N);
    uint32_t conv_state_head_offset = 0u;
    if (has_head_range && conv_cs_n >= head_end) {
        conv_state_n_total = static_cast<uint32_t>(conv_cs_n);
        conv_state_head_offset = static_cast<uint32_t>(head_start);
    } else {
        TORCH_CHECK(conv_cs_n == N,
                    "conv_state must have shape [C, L>=S+2, 3*P] (3*P=", 3 * P,
                    (has_head_range ? " or full 3*P_total with N_total >= head_end" : ""),
                    "), got shape=", conv_state.sizes());
    }
    const int64_t conv_row_elems = conv_state.size(2);
    const int64_t conv_inner = conv_state.size(1) * conv_row_elems;
    const int64_t conv_align = conv_state_is_fp32 ? 8 : 16;
    TORCH_CHECK(conv_state.stride(2) == 1 && conv_state.stride(1) == conv_row_elems &&
                    conv_state.stride(0) >= 0 && (conv_state.size(0) <= 1 || conv_state.stride(0) >= conv_inner) &&
                    (conv_state.stride(0) % conv_align) == 0,
                "conv_state inner [L, 3*P_cs] must be contiguous and slot stride(0) non-overlapping 32B-aligned, got strides=",
                conv_state.strides());
    const uint64_t stride_conv_slot =
        static_cast<uint64_t>((conv_state.size(0) <= 1) ? conv_inner : conv_state.stride(0));
    check_nd_format(conv_state, "conv_state");
    check_32b_aligned(conv_state, "conv_state");

    check_dtype_3(recurrent_state, at::kFloat, at::kBFloat16, at::kHalf, "recurrent_state");
    const uint32_t rec_state_dtype_code =
        (recurrent_state.scalar_type() == at::kBFloat16) ? 1u :
        ((recurrent_state.scalar_type() == at::kHalf) ? 2u : 0u);
    const bool rec_state_is_bf16 = (rec_state_dtype_code != 0u);
    const bool rec_state_is_5d = (recurrent_state.dim() == 5);
    const int64_t rec_inner = N * 128 * 128;
    const int64_t rec_align = rec_state_is_bf16 ? 16 : 8;
    uint64_t stride_rec_slot = 0ull;
    uint64_t stride_rec_step = 0ull;
    if (rec_state_is_5d) {
        TORCH_CHECK(!has_replay,
                    "5D recurrent_state [R, L, N, 128, 128] is only supported in non-ReplaySSM Legacy mode");
        TORCH_CHECK(recurrent_state.size(1) >= S &&
                        recurrent_state.size(2) == N && recurrent_state.size(3) == 128 && recurrent_state.size(4) == 128,
                    "5D recurrent_state must have shape [R, L>=S, N, 128, 128], got shape=", recurrent_state.sizes());
        const int64_t L_rec = recurrent_state.size(1);
        TORCH_CHECK(recurrent_state.stride(4) == 1 && recurrent_state.stride(3) == 128 &&
                        recurrent_state.stride(2) == 128 * 128 &&
                        recurrent_state.stride(1) >= 0 && (L_rec <= 1 || recurrent_state.stride(1) >= rec_inner) &&
                        (recurrent_state.stride(1) % rec_align) == 0,
                    "5D recurrent_state inner [N, 128, 128] must be contiguous and step stride(1) non-overlapping 32B-aligned, got strides=",
                    recurrent_state.strides());
        const int64_t rec_step_stride = (L_rec <= 1) ? rec_inner : recurrent_state.stride(1);
        TORCH_CHECK(recurrent_state.stride(0) >= 0 &&
                        (recurrent_state.size(0) <= 1 || recurrent_state.stride(0) >= L_rec * rec_step_stride) &&
                        (recurrent_state.stride(0) % rec_align) == 0,
                    "5D recurrent_state slot stride(0) must be non-overlapping and 32B-aligned, got strides=",
                    recurrent_state.strides());
        stride_rec_step = static_cast<uint64_t>(rec_step_stride);
        stride_rec_slot = static_cast<uint64_t>(
            (recurrent_state.size(0) <= 1) ? (L_rec * rec_step_stride) : recurrent_state.stride(0));
    } else {
        TORCH_CHECK(recurrent_state.dim() == 4 &&
                        recurrent_state.size(1) == N && recurrent_state.size(2) == 128 && recurrent_state.size(3) == 128,
                    "recurrent_state must have shape [R, N, 128, 128] or [R, L>=S, N, 128, 128], got shape=",
                    recurrent_state.sizes());
        TORCH_CHECK(recurrent_state.stride(3) == 1 && recurrent_state.stride(2) == 128 &&
                        recurrent_state.stride(1) == 128 * 128 && recurrent_state.stride(0) >= 0 &&
                        (recurrent_state.size(0) <= 1 || recurrent_state.stride(0) >= rec_inner) &&
                        (recurrent_state.stride(0) % rec_align) == 0,
                    "recurrent_state inner [N, 128, 128] must be contiguous and slot stride(0) non-overlapping 32B-aligned, got strides=",
                    recurrent_state.strides());
        stride_rec_slot =
            static_cast<uint64_t>((recurrent_state.size(0) <= 1) ? rec_inner : recurrent_state.stride(0));
    }
    check_nd_format(recurrent_state, "recurrent_state");
    check_32b_aligned(recurrent_state, "recurrent_state");

    // Validate optional Zero-Copy Dual-Pool initial_state_source + initial_state_indices (Legacy Scheme B)
    const bool has_init_src = initial_state_source.has_value() && initial_state_source.value().defined();
    const bool has_init_idx = initial_state_indices.has_value() && initial_state_indices.value().defined();
    TORCH_CHECK(has_init_src == has_init_idx,
                "initial_state_source and initial_state_indices must be both provided or both None");
    TORCH_CHECK(!(has_init_src && has_replay),
                "initial_state_source is only supported in non-ReplaySSM Legacy mode (cannot combine with replayssm_* tensors)");
    const void *init_src_ptr = recurrent_state.data_ptr();
    const void *init_idx_ptr = nullptr;
    uint32_t init_idx_len = 0u;
    uint32_t init_pool_size = static_cast<uint32_t>(recurrent_state.size(0));
    uint64_t stride_init_slot = stride_rec_slot;
    uint32_t init_state_dtype_code = rec_state_dtype_code;
    bool init_state_is_bf16 = rec_state_is_bf16;
    if (has_init_src) {
        const auto &isrc = initial_state_source.value();
        const auto &iidx = initial_state_indices.value();
        check_same_npu(isrc, device, "initial_state_source");
        check_no_grad_if_enabled(isrc, "initial_state_source");
        check_dtype_3(isrc, at::kFloat, at::kBFloat16, at::kHalf, "initial_state_source");
        init_state_dtype_code =
            (isrc.scalar_type() == at::kBFloat16) ? 1u :
            ((isrc.scalar_type() == at::kHalf) ? 2u : 0u);
        init_state_is_bf16 = (init_state_dtype_code != 0u);
        TORCH_CHECK(isrc.dim() == 4 &&
                        isrc.size(1) == N && isrc.size(2) == 128 && isrc.size(3) == 128,
                    "initial_state_source must have shape [R_src, N, 128, 128], got shape=", isrc.sizes());
        const int64_t init_align = init_state_is_bf16 ? 16 : 8;
        TORCH_CHECK(isrc.stride(3) == 1 && isrc.stride(2) == 128 &&
                        isrc.stride(1) == 128 * 128 && isrc.stride(0) >= 0 &&
                        (isrc.size(0) <= 1 || isrc.stride(0) >= rec_inner) &&
                        (isrc.stride(0) % init_align) == 0,
                    "initial_state_source inner [N, 128, 128] must be contiguous and slot stride(0) non-overlapping 32B-aligned, got strides=",
                    isrc.strides());
        check_nd_format(isrc, "initial_state_source");
        check_32b_aligned(isrc, "initial_state_source");
        stride_init_slot = static_cast<uint64_t>((isrc.size(0) <= 1) ? rec_inner : isrc.stride(0));
        init_src_ptr = isrc.data_ptr();
        init_pool_size = static_cast<uint32_t>(isrc.size(0));

        check_same_npu(iidx, device, "initial_state_indices");
        check_dtype_2(iidx, at::kInt, at::kLong, "initial_state_indices");
        TORCH_CHECK(iidx.is_contiguous() && iidx.numel() <= B,
                    "initial_state_indices must be contiguous INT32/INT64 [<=B], got shape=", iidx.sizes());
        init_idx_ptr = iidx.data_ptr();
        init_idx_len = static_cast<uint32_t>(iidx.numel());
        if (iidx.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_INIT_IDX;
        }
    }

    check_dtype_2(conv_state_indices, at::kInt, at::kLong, "conv_state_indices");
    TORCH_CHECK(conv_state_indices.is_contiguous() && conv_state_indices.numel() <= B,
                "conv_state_indices must be contiguous INT32/INT64 [<=B], got shape=", conv_state_indices.sizes());
    if (conv_state_indices.scalar_type() == at::kLong) {
        idx_i64_mask |= megakda::MKDA_I64_CONV_IDX;
    }
    check_dtype_2(ssm_state_indices, at::kInt, at::kLong, "ssm_state_indices");
    if (has_replay || rec_state_is_5d) {
        TORCH_CHECK(ssm_state_indices.is_contiguous() && ssm_state_indices.numel() <= B,
                    "ssm_state_indices must be contiguous INT32/INT64 [<=B] (1 slot/req) in ReplaySSM / 5D recurrent_state mode, got shape=",
                    ssm_state_indices.sizes());
    } else {
        TORCH_CHECK(ssm_state_indices.is_contiguous() && ssm_state_indices.numel() <= B * S,
                    "ssm_state_indices must be contiguous INT32/INT64 [<=B*S] in 4D legacy Snapshot-All mode, got shape=",
                    ssm_state_indices.sizes());
    }
    if (ssm_state_indices.scalar_type() == at::kLong) {
        idx_i64_mask |= megakda::MKDA_I64_SSM_IDX;
    }

    const bool has_conv_acc = conv_num_accepted_tokens.has_value() && conv_num_accepted_tokens.value().defined();
    const void *conv_acc_ptr = nullptr;
    uint32_t conv_acc_len = 0u;
    if (has_conv_acc) {
        const auto &ca = conv_num_accepted_tokens.value();
        check_same_npu(ca, device, "conv_num_accepted_tokens");
        check_dtype_2(ca, at::kInt, at::kLong, "conv_num_accepted_tokens");
        TORCH_CHECK(ca.is_contiguous() && ca.numel() <= B,
                    "conv_num_accepted_tokens must be contiguous INT32/INT64 [<=B], got shape=", ca.sizes());
        conv_acc_ptr = ca.data_ptr();
        conv_acc_len = static_cast<uint32_t>(ca.numel());
        if (ca.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_CONV_ACC;
        }
    }
    const bool has_num_acc = num_accepted_tokens.has_value() && num_accepted_tokens.value().defined();
    const void *num_acc_ptr = nullptr;
    uint32_t num_acc_len = 0u;
    if (has_num_acc) {
        const auto &na = num_accepted_tokens.value();
        check_same_npu(na, device, "num_accepted_tokens");
        check_dtype_2(na, at::kInt, at::kLong, "num_accepted_tokens");
        TORCH_CHECK(na.is_contiguous() && na.numel() <= B,
                    "num_accepted_tokens must be contiguous INT32/INT64 [<=B], got shape=", na.sizes());
        num_acc_ptr = na.data_ptr();
        num_acc_len = static_cast<uint32_t>(na.numel());
        if (na.scalar_type() == at::kLong) {
            idx_i64_mask |= megakda::MKDA_I64_NUM_ACC;
        }
    }

    // Validate output_gate vs (output_gate_a_weight, output_gate_b_weight) vs output_gate_projection_weight
    const bool has_ext_gate = output_gate.has_value() && output_gate.value().defined();
    const bool has_ga = output_gate_a_weight.has_value() && output_gate_a_weight.value().defined();
    const bool has_gb = output_gate_b_weight.has_value() && output_gate_b_weight.value().defined();
    TORCH_CHECK(has_ga == has_gb,
                "output_gate_a_weight and output_gate_b_weight must be both provided or both None");
    const bool has_lowrank_gate = has_ga;
    TORCH_CHECK(!(has_ext_gate && has_lowrank_gate),
                "output_gate and (output_gate_a_weight, output_gate_b_weight) are mutually exclusive");
    const void *ext_gate_ptr = nullptr;
    const void *w_z_ptr = nullptr;
    const void *w_gate_a_ptr = nullptr;
    const void *w_gate_b_ptr = nullptr;
    uint32_t gate_rank = 0u;
    uint32_t gate_a_is_nd = 0u;
    uint32_t gate_b_is_nd = 0u;
    uint32_t w_gate_b_n_total = static_cast<uint32_t>(N);
    uint32_t w_gate_b_head_offset = 0u;
    uint32_t w_z_n_total = static_cast<uint32_t>(N);
    uint32_t w_z_head_offset = 0u;
    uint64_t stride_ext_gate_row = static_cast<uint64_t>(P);
    bool ext_gate_is_ragged_2d = false;
    uint64_t ext_gate_raw_2d_stride = static_cast<uint64_t>(P);
    const void *ext_gate_raw_2d_ptr = nullptr;
    if (has_ext_gate) {
        TORCH_CHECK(!has_ga_sc, "output_gate_a_weight_scale cannot be set when using external output_gate");
        const auto &g = output_gate.value();
        TORCH_CHECK(is_npu_tensor(g) && g.device() == hidden_states.device(),
                    "output_gate must be on the same NPU device as hidden_states");
        check_dtype(g, at::kBFloat16, "output_gate");
        check_nd_format(g, "output_gate");
        check_32b_aligned(g, "output_gate");
        check_no_grad_if_enabled(g, "output_gate");
        int64_t gate_row_stride = P;
        int64_t gate_head_offset = 0;
        if (g.dim() == 3 && g.size(0) == B && g.size(1) == S && (g.size(2) % 128) == 0) {
            const int64_t g_n = g.size(2) / 128;
            if (has_head_range && g_n >= head_end) {
                gate_head_offset = head_start;
            } else {
                TORCH_CHECK(g_n == N, "output_gate [B, S, P_g] must have P_g == P (or full >= head_end*128), got ", g.sizes());
            }
            TORCH_CHECK(g.stride(2) == 1, "output_gate inner dim must be contiguous, got strides=", g.strides());
            const int64_t min_row = g.size(2);
            if (B > 0) {
                gate_row_stride = (S > 1) ? g.stride(1) : ((B > 1) ? g.stride(0) : min_row);
                TORCH_CHECK(gate_row_stride >= min_row && (gate_row_stride % 16) == 0 &&
                                (B <= 1 || g.stride(0) == S * gate_row_stride),
                            "output_gate [B, S, P_g] row stride must be >= P_g, 32B-aligned, and uniform across B, got strides=",
                            g.strides());
            }
        } else if (g.dim() == 2 &&
                   ((need_ragged_2d && g.size(0) == T_2d) || g.size(0) == B * S) &&
                   (g.size(1) % 128) == 0) {
            const int64_t g_n = g.size(1) / 128;
            if (has_head_range && g_n >= head_end) {
                gate_head_offset = head_start;
            } else {
                TORCH_CHECK(g_n == N, "output_gate [rows, P_g] must have P_g == P (or full >= head_end*128), got ", g.sizes());
            }
            TORCH_CHECK(g.stride(1) == 1, "output_gate inner dim must be contiguous, got strides=", g.strides());
            const int64_t min_row = g.size(1);
            gate_row_stride = min_row;
            if (g.size(0) > 1) {
                gate_row_stride = g.stride(0);
                TORCH_CHECK(gate_row_stride >= min_row && (gate_row_stride % 16) == 0,
                            "output_gate [rows, P_g] row stride must be >= P_g and 32B-aligned, got strides=",
                            g.strides());
            }
            if (need_ragged_2d && g.size(0) == T_2d) {
                ext_gate_is_ragged_2d = true;
            }
        } else if (g.dim() == 4 && g.size(0) == B && g.size(1) == S && g.size(3) == 128) {
            const int64_t g_n = g.size(2);
            if (has_head_range && g_n >= head_end) {
                gate_head_offset = head_start;
            } else {
                TORCH_CHECK(g_n == N, "output_gate [B, S, N_g, 128] must have N_g == N (or full >= head_end), got ", g.sizes());
            }
            TORCH_CHECK(g.stride(3) == 1 && g.stride(2) == 128,
                        "output_gate [B, S, N_g, 128] inner [N_g, 128] must be contiguous, got strides=", g.strides());
            const int64_t min_row = g_n * 128;
            if (B > 0) {
                gate_row_stride = (S > 1) ? g.stride(1) : ((B > 1) ? g.stride(0) : min_row);
                TORCH_CHECK(gate_row_stride >= min_row && (gate_row_stride % 16) == 0 &&
                                (B <= 1 || g.stride(0) == S * gate_row_stride),
                            "output_gate [B, S, N_g, 128] row stride must be >= N_g*128, 32B-aligned, and uniform across B, got strides=",
                            g.strides());
            }
        } else {
            TORCH_CHECK(false,
                        "output_gate must have shape [B, S, P], [B*S, P], [T, P], or [B, S, N, 128], got ", g.sizes());
        }
        stride_ext_gate_row = static_cast<uint64_t>(gate_row_stride);
        ext_gate_ptr = static_cast<const uint8_t *>(g.data_ptr()) +
                       static_cast<size_t>(gate_head_offset) * 128u * 2u;
        if (ext_gate_is_ragged_2d) {
            ext_gate_raw_2d_ptr = ext_gate_ptr;
            ext_gate_raw_2d_stride = stride_ext_gate_row;
            stride_ext_gate_row = static_cast<uint64_t>(P);
        }
        w_z_ptr = nullptr;
    } else if (has_lowrank_gate) {
        const auto &ga = output_gate_a_weight.value();
        const auto &gb = output_gate_b_weight.value();
        check_same_npu(ga, device, "output_gate_a_weight");
        check_same_npu(gb, device, "output_gate_b_weight");
        check_no_grad_if_enabled(ga, "output_gate_a_weight");
        check_no_grad_if_enabled(gb, "output_gate_b_weight");
        check_dtype(ga, main_w_dtype, "output_gate_a_weight");
        check_dtype(gb, at::kBFloat16, "output_gate_b_weight");
        TORCH_CHECK(ga.dim() == 2 && ga.size(1) == H,
                    "output_gate_a_weight must be 2D [r, H] ([r, ", H, "]), got ", ga.sizes());
        const int64_t r = ga.size(0);
        TORCH_CHECK(r >= 16 && (r % 16) == 0 && r <= 65536,
                    "output_gate_a_weight rank r must be a multiple of 16 in [16, 65536], got r=", r);
        if (weight_mxfp8) {
            TORCH_CHECK(has_ga_sc, "output_gate_a_weight_scale is required when using MXFP8 low-rank gate");
            check_mx_scale_tensor(output_gate_a_weight_scale.value(), r, H, device, "output_gate_a_weight_scale");
            w_ga_scale_ptr = output_gate_a_weight_scale.value().data_ptr();
        }
        TORCH_CHECK(gb.dim() == 2 && (gb.size(0) % 128) == 0 && gb.size(1) == r,
                    "output_gate_b_weight must be 2D [P_gb, r] ([", P, ", ", r, "]), got ", gb.sizes());
        const int64_t gb_n = gb.size(0) / 128;
        if (has_head_range && gb_n >= head_end) {
            w_gate_b_n_total = static_cast<uint32_t>(gb_n);
            w_gate_b_head_offset = static_cast<uint32_t>(head_start);
        } else {
            TORCH_CHECK(gb_n == N,
                        "output_gate_b_weight must be 2D [P, r] ([", P, ", ", r, "])",
                        (has_head_range ? " or full [P_total, r] with N_total >= head_end" : ""),
                        ", got ", gb.sizes());
        }
        const bool ga_nd = is_nd_format(ga);
        TORCH_CHECK(ga_nd || is_nz_format(ga),
                    "output_gate_a_weight must be ND or FRACTAL_NZ format (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(ga)), ")");
        if (ga_nd) {
            TORCH_CHECK(ga.is_contiguous(), "output_gate_a_weight must be contiguous when using ND format");
        }
        check_32b_aligned(ga, "output_gate_a_weight");
        const bool gb_nd = is_nd_format(gb);
        TORCH_CHECK(gb_nd || is_nz_format(gb),
                    "output_gate_b_weight must be ND or FRACTAL_NZ format (got format=",
                    static_cast<int>(at_npu::native::get_npu_format(gb)), ")");
        if (gb_nd) {
            TORCH_CHECK(gb.is_contiguous(), "output_gate_b_weight must be contiguous when using ND format");
        }
        check_32b_aligned(gb, "output_gate_b_weight");
        w_gate_a_ptr = ga.data_ptr();
        w_gate_b_ptr = gb.data_ptr();
        gate_rank = static_cast<uint32_t>(r);
        gate_a_is_nd = ga_nd ? 1u : 0u;
        gate_b_is_nd = gb_nd ? 1u : 0u;
        w_z_ptr = nullptr;
        ext_gate_ptr = nullptr;
    } else {
        TORCH_CHECK(!weight_mxfp8,
                    "MXFP8 mode requires external output_gate or fused low-rank (output_gate_a_weight, output_gate_b_weight); "
                    "full output_gate_projection_weight is not supported in MXFP8");
        TORCH_CHECK(output_gate_projection_weight.has_value() && output_gate_projection_weight.value().defined(),
                    "output_gate_projection_weight must be provided when output_gate and (output_gate_a_weight, output_gate_b_weight) are None");
        const auto &wz = output_gate_projection_weight.value();
        check_same_npu(wz, device, "output_gate_projection_weight");
        check_no_grad_if_enabled(wz, "output_gate_projection_weight");
        check_dtype(wz, at::kBFloat16, "output_gate_projection_weight");
        TORCH_CHECK(wz.dim() == 2 && wz.size(1) == H && (wz.size(0) % 128) == 0,
                    "output_gate_projection_weight must be [P_z, H], got ", wz.sizes());
        const int64_t wz_n = wz.size(0) / 128;
        if (has_head_range && wz_n >= head_end) {
            w_z_n_total = static_cast<uint32_t>(wz_n);
            w_z_head_offset = static_cast<uint32_t>(head_start);
        } else {
            TORCH_CHECK(wz_n == N,
                        "output_gate_projection_weight must be [P, H] ([", P, ", ", H, "])",
                        (has_head_range ? " or full [P_total, H] with N_total >= head_end" : ""),
                        ", got ", wz.sizes());
        }
        check_weight_format(wz, weight_nd, "output_gate_projection_weight");
        w_z_ptr = wz.data_ptr();
    }

    TORCH_CHECK(std::isfinite(scale), "scale must be finite");
    TORCH_CHECK(std::isfinite(lower_bound) && megakda::is_valid_lower_bound(lower_bound),
                "lower_bound must be in [-5, 0]");
    TORCH_CHECK(std::isfinite(rms_norm_eps) && rms_norm_eps > 0.0, "rms_norm_eps must be positive");
    if (has_sg_src || has_sg_dst || has_tp) {
        TORCH_CHECK(weight_mxfp8 && has_lowrank_gate,
                    "seq_gather / in-kernel TP require MXFP8 weights with low-rank output gate "
                    "(output_gate_a_weight, output_gate_b_weight)");
    }

    if (has_out) {
        const auto &ot = out.value();
        check_same_npu(ot, device, "out");
        check_no_grad_if_enabled(ot, "out");
        check_dtype(ot, at::kBFloat16, "out");
        check_nd_format(ot, "out");
        check_32b_aligned(ot, "out");
        TORCH_CHECK(ot.is_contiguous(), "out must be contiguous BF16 ND, got strides=", ot.strides());
        const bool out_ok = (has_tp || has_sg_dst || has_sg_src)
            ? ((ot.dim() == 2 && ot.size(0) == B_out_local * S && ot.size(1) == H) ||
               (ot.dim() == 3 && ot.size(0) == B_out_local && ot.size(1) == S && ot.size(2) == H))
            : (hidden_is_2d
                ? ((ot.dim() == 2 && ot.size(0) == T_2d && ot.size(1) == H) ||
                   (!need_ragged_2d && ot.dim() == 3 && ot.size(0) == B && ot.size(1) == S && ot.size(2) == H))
                : ((ot.dim() == 3 && ot.size(0) == B && ot.size(1) == S && ot.size(2) == H) ||
                   (ot.dim() == 2 && ot.size(0) == B * S && ot.size(1) == H)));
        TORCH_CHECK(out_ok, "out shape ", ot.sizes(), " does not match expected output shape (",
                    B_out_local, ", ", S, ", ", H, ") or (", B_out_local * S, ", ", H, ")");
    }

    // Graceful empty batch (B == 0 or TP B_local == 0 or non-gather 2D T == 0) after full contract validation
    if (B == 0 || (has_tp && B_local == 0) || (!has_tp && !has_sg_src && hidden_is_2d && T_2d == 0)) {
        if (has_out) {
            at::Tensor out_t = out.value();
            if (out_t.numel() > 0) {
                out_t.zero_();
            }
            return out_t;
        }
        if (has_tp || has_sg_dst || has_sg_src) {
            if (hidden_is_2d) {
                return (B_out_local > 0) ? at::zeros({B_out_local * S, H}, hidden_states.options().dtype(at::kBFloat16))
                                         : at::empty({0, H}, hidden_states.options().dtype(at::kBFloat16));
            }
            return (B_out_local > 0) ? at::zeros({B_out_local, S, H}, hidden_states.options().dtype(at::kBFloat16))
                                     : at::empty({0, S, H}, hidden_states.options().dtype(at::kBFloat16));
        }
        if (hidden_is_2d) {
            return (T_2d > 0) ? at::zeros({T_2d, H}, hidden_states.options().dtype(at::kBFloat16))
                              : at::empty({0, H}, hidden_states.options().dtype(at::kBFloat16));
        }
        return at::empty({0, S, H}, hidden_states.options().dtype(at::kBFloat16));
    }
    TORCH_CHECK(conv_state.size(0) > 0 && recurrent_state.size(0) > 0,
                "conv_state and recurrent_state pools must be non-empty when B > 0");
    if (has_replay) {
        TORCH_CHECK(replayssm_rawv.value().size(0) > 0,
                    "replayssm cache pool must be non-empty when B > 0");
    }
    if (has_init_src) {
        TORCH_CHECK(initial_state_source.value().size(0) > 0,
                    "initial_state_source pool must be non-empty when B > 0");
    }

    const int32_t pad_slot_id =
        pad_slot_id_opt.has_value() ? check_i32_range(pad_slot_id_opt.value(), "pad_slot_id")
                                    : ((has_replay || has_init_src || rec_state_is_5d) ? -1 : 0);

    // 2. Acquire active NPU stream & effective AI Core quota natively via ACLRT
    const c10::DeviceGuard dev_guard(device);
    const int32_t dev_id = static_cast<int32_t>(device.index());
    const auto npu_stream = c10_npu::getCurrentNPUStream(device.index());
    const aclrtStream stream = npu_stream.stream();
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");
    const int32_t num_cores = cce_mega_kda_effective_ai_cores(dev_id, stream);

    // 3. Plan batch-group schedule & allocate transient workspace directly from NPUCachingAllocator
    const uint32_t runtime_flags = get_env_runtime_flags();
    const auto sc = megakda::plan_group_schedule(
        static_cast<uint32_t>(B), static_cast<uint32_t>(S), static_cast<uint32_t>(N), get_env_max_group_rows(), weight_mxfp8);
    const uint32_t group_m_tiles = megakda::mkda_ceil_div(sc.group_b, sc.m_tile_seqs);
    const bool need_raw_qkv =
        (sc.num_slots > 1u) ||
        ((sc.num_groups == 1u) &&
         (megakda::use_bal28_single_group(group_m_tiles, sc.group_rows, static_cast<uint32_t>(N), runtime_flags) ||
          megakda::use_head_panel_stream_ws(group_m_tiles, static_cast<uint32_t>(B), static_cast<uint32_t>(S), static_cast<uint32_t>(N), runtime_flags)));
    const uint32_t ragged_rows = need_ragged_2d ? static_cast<uint32_t>(B * S) : 0u;
    const bool need_x_fp8_buf = weight_mxfp8 && (need_ragged_2d || !hidden_is_prequant_fp8 || has_sg_src || has_tp);
    const bool need_out_packed_buf = (!has_tp) && has_sg_dst;
    const auto ws_layout = megakda::compute_workspace_layout(
        sc.group_rows, static_cast<uint32_t>(N), sc.num_slots, has_ext_gate, need_raw_qkv, gate_rank,
        ragged_rows, static_cast<uint32_t>(H), ext_gate_is_ragged_2d,
        weight_mxfp8, static_cast<uint32_t>(B * S), need_x_fp8_buf, need_out_packed_buf);

    const at::Tensor ws = at::empty(
        {static_cast<int64_t>(ws_layout.total_bytes)}, hidden_states.options().dtype(at::kByte));
    at::Tensor output = has_out
        ? out.value()
        : ((has_tp || has_sg_dst || has_sg_src)
            ? (hidden_is_2d
                ? at::empty({B_out_local * S, H}, hidden_states.options().dtype(at::kBFloat16))
                : at::empty({B_out_local, S, H}, hidden_states.options().dtype(at::kBFloat16)))
            : (hidden_is_2d
                ? at::empty({T_2d, H}, hidden_states.options().dtype(at::kBFloat16))
                : at::empty({B, S, H}, hidden_states.options().dtype(at::kBFloat16))));

    // Never call recordStream on same-stream local allocations (ws, output), and skip all
    // recordStream calls during NPUGraph capture: in torch_npu, recordStream during capture
    // pins allocator blocks in event-pending state until capture_end(), preventing cross-layer
    // memory reuse and causing linear per-layer HBM growth (BUG-14).
    aclmdlRICaptureStatus cap_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI cap_ri = nullptr;
    const bool is_capturing =
        (aclmdlRICaptureGetInfo(stream, &cap_status, &cap_ri) == ACL_SUCCESS) &&
        (cap_status != ACL_MODEL_RI_CAPTURE_STATUS_NONE);
    if (!is_capturing) {
    const at::Tensor *tensors_to_record[] = {
        &hidden_states, &qkv_projection_weight, &decay_projection_a_weight,
        &decay_projection_b_weight, &beta_projection_weight, &output_norm_weight,
        &output_projection_weight, &conv1d_weight, &conv_state, &recurrent_state,
        &conv_state_indices, &ssm_state_indices, &A_log, &dt_bias,
    };
    for (const at::Tensor *t : tensors_to_record) {
        c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), npu_stream);
    }
    if (weight_mxfp8) {
        c10_npu::NPUCachingAllocator::recordStream(qkv_projection_weight_scale->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(decay_projection_a_weight_scale->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(beta_projection_weight_scale->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(output_projection_weight_scale->storage().data_ptr(), npu_stream);
        if (has_ga_sc) {
            c10_npu::NPUCachingAllocator::recordStream(output_gate_a_weight_scale->storage().data_ptr(), npu_stream);
        }
        if (has_hid_sc) {
            c10_npu::NPUCachingAllocator::recordStream(hidden_states_scale->storage().data_ptr(), npu_stream);
        }
    }
    if (has_conv_acc) {
        c10_npu::NPUCachingAllocator::recordStream(conv_num_accepted_tokens->storage().data_ptr(), npu_stream);
    }
    if (has_num_acc) {
        c10_npu::NPUCachingAllocator::recordStream(num_accepted_tokens->storage().data_ptr(), npu_stream);
    }
    if (has_qstart) {
        c10_npu::NPUCachingAllocator::recordStream(query_start_loc->storage().data_ptr(), npu_stream);
    }
    if (has_ext_gate) {
        c10_npu::NPUCachingAllocator::recordStream(output_gate->storage().data_ptr(), npu_stream);
    } else if (has_lowrank_gate) {
        c10_npu::NPUCachingAllocator::recordStream(output_gate_a_weight->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(output_gate_b_weight->storage().data_ptr(), npu_stream);
    } else {
        c10_npu::NPUCachingAllocator::recordStream(output_gate_projection_weight->storage().data_ptr(), npu_stream);
    }
    if (has_replay) {
        c10_npu::NPUCachingAllocator::recordStream(replayssm_rawv->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(replayssm_rawk->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(replayssm_g->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(replayssm_beta->storage().data_ptr(), npu_stream);
        if (ring_idx_ptr != nullptr) {
            c10_npu::NPUCachingAllocator::recordStream(replayssm_ring_indices->storage().data_ptr(), npu_stream);
        }
        if (trk_idx_ptr != nullptr) {
            c10_npu::NPUCachingAllocator::recordStream(replayssm_track_indices->storage().data_ptr(), npu_stream);
            c10_npu::NPUCachingAllocator::recordStream(replayssm_steps_to_track->storage().data_ptr(), npu_stream);
        }
    }
    if (has_init_src) {
        c10_npu::NPUCachingAllocator::recordStream(initial_state_source->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(initial_state_indices->storage().data_ptr(), npu_stream);
    }
    if (has_sg_src) {
        c10_npu::NPUCachingAllocator::recordStream(seq_gather_src->storage().data_ptr(), npu_stream);
    }
    if (has_sg_dst) {
        c10_npu::NPUCachingAllocator::recordStream(seq_gather_dst->storage().data_ptr(), npu_stream);
    }
    if (has_pad_msk) {
        c10_npu::NPUCachingAllocator::recordStream(seq_pad_mask->storage().data_ptr(), npu_stream);
    }
    if (has_out_msk) {
        c10_npu::NPUCachingAllocator::recordStream(seq_out_zero_mask->storage().data_ptr(), npu_stream);
    }
    if (has_out) {
        c10_npu::NPUCachingAllocator::recordStream(output.storage().data_ptr(), npu_stream);
    }
    if (has_tp) {
        c10_npu::NPUCachingAllocator::recordStream(tp_peer_sym_ptrs->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(tp_epoch->storage().data_ptr(), npu_stream);
    }
    }  // !is_capturing

    // 4. Populate POD params & dispatch specialized CCE kernel (HasExtGate x WeightND)
    auto *ws_base_u8 = static_cast<uint8_t *>(ws.data_ptr());
    megakda::MegaKdaParams p{};
    p.hidden                   = (has_sg_src || has_tp)
                                     ? static_cast<const void *>(ws_base_u8 + ws_layout.off_x_fp8)
                                     : (need_ragged_2d ? static_cast<const void *>(ws_base_u8 + ws_layout.off_hidden_packed)
                                                       : hidden_states.data_ptr());
    p.w_qkv                    = qkv_projection_weight.data_ptr();
    p.w_fa                     = decay_projection_a_weight.data_ptr();
    p.w_fb                     = decay_projection_b_weight.data_ptr();
    p.w_beta                   = w_beta_ptr;
    p.w_z                      = w_z_ptr;
    p.ext_output_gate          = ext_gate_is_ragged_2d ? static_cast<const void *>(ws_base_u8 + ws_layout.off_gate_packed)
                                                       : ext_gate_ptr;
    p.output_norm_weight       = output_norm_weight.data_ptr();
    p.w_o                      = w_o_ptr;
    p.conv1d_weight            = conv1d_weight.data_ptr();
    p.conv_state               = conv_state.data_ptr();
    p.recurrent_state          = recurrent_state.data_ptr();
    p.conv_state_indices       = conv_state_indices.data_ptr();
    p.ssm_state_indices        = ssm_state_indices.data_ptr();
    p.conv_num_accepted_tokens = conv_acc_ptr;
    p.num_accepted_tokens      = num_acc_ptr;
    p.A_log                    = a_log_ptr;
    p.dt_bias                  = dt_bias_ptr;
    p.output                   = ((!has_tp && has_sg_dst) || need_ragged_2d)
                                     ? static_cast<void *>(ws_base_u8 + ws_layout.off_output_packed)
                                     : output.data_ptr();
    p.workspace                = ws.data_ptr();

    p.B              = static_cast<uint32_t>(B);
    p.S              = static_cast<uint32_t>(S);
    p.H              = static_cast<uint32_t>(H);
    p.N              = static_cast<uint32_t>(N);
    p.P              = static_cast<uint32_t>(P);
    p.N_pad          = megakda::mkda_ceil_align(static_cast<uint32_t>(N), megakda::FRACTAL_W);
    p.conv_state_len = static_cast<uint32_t>(conv_state.size(1));
    p.conv_layout    = conv_layout;
    p.num_cores      = static_cast<uint32_t>(num_cores);

    p.group_b        = sc.group_b;
    p.group_rows     = sc.group_rows;
    p.num_groups     = sc.num_groups;
    p.num_slots      = sc.num_slots;
    p.m_tile_seqs    = sc.m_tile_seqs;
    p.m_tile_rows    = sc.m_tile_rows;
    uint32_t launch_flags = runtime_flags;
    if (sc.num_groups == 1u && sc.m_tile_seqs > 0u) {
        const uint32_t g_m_tiles = (sc.group_b + sc.m_tile_seqs - 1u) / sc.m_tile_seqs;
        const auto hp = megakda::plan_head_panel_stream(
            sc.num_groups, g_m_tiles, static_cast<uint32_t>(B), static_cast<uint32_t>(S),
            static_cast<uint32_t>(N), static_cast<uint32_t>(H),
            static_cast<uint32_t>(num_cores), runtime_flags, weight_mxfp8, weight_nd);
        if (hp.enabled != 0u) {
            launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM;
        } else if (weight_mxfp8 && (has_ext_gate || has_lowrank_gate)) {
            const bool use_fused_conv_g1_host =
                rec_state_is_bf16 && (!conv_state_is_fp32) && (has_replay || init_state_is_bf16);
            const auto hp_dm = megakda::plan_head_panel_stream_dual_m(
                sc.num_groups, g_m_tiles, static_cast<uint32_t>(B), static_cast<uint32_t>(S),
                static_cast<uint32_t>(N), static_cast<uint32_t>(H),
                static_cast<uint32_t>(num_cores), runtime_flags, weight_mxfp8, use_fused_conv_g1_host);
            if (hp_dm.enabled != 0u) {
                launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM_DUAL_M;
            }
        }
    } else if (sc.num_groups > 1u && sc.m_tile_seqs > 0u && weight_mxfp8 && (has_ext_gate || has_lowrank_gate)) {
        const bool use_fused_conv_g1_host =
            rec_state_is_bf16 && (!conv_state_is_fp32) && (has_replay || init_state_is_bf16);
        if (megakda::use_m384_multi_group_stream(
                sc.num_groups, sc.group_rows, static_cast<uint32_t>(B), static_cast<uint32_t>(S),
                static_cast<uint32_t>(N), static_cast<uint32_t>(H),
                static_cast<uint32_t>(num_cores), runtime_flags,
                weight_mxfp8, use_fused_conv_g1_host, ext_gate_is_ragged_2d, has_tp)) {
            launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM_DUAL_M;
        }
    }
    p.runtime_flags  = launch_flags;

    p.ws_off_q       = ws_layout.off_q;
    p.ws_off_k       = ws_layout.off_k;
    p.ws_off_v       = ws_layout.off_v;
    p.ws_off_decay   = ws_layout.off_decay;
    p.ws_off_beta    = ws_layout.off_beta;
    p.ws_off_gate    = ws_layout.off_gate;
    p.ws_slot_bytes  = ws_layout.slot_bytes;
    p.ws_off_raw_qkv = ws_layout.off_raw_qkv;
    p.ws_off_fa_tmp  = ws_layout.off_fa_tmp;

    p.scale          = static_cast<float>(scale);
    p.lower_bound    = static_cast<float>(lower_bound);
    p.rms_norm_eps   = static_cast<float>(rms_norm_eps);
    p.pad_slot_id    = pad_slot_id;

    p.replayssm_rawv           = rv_ptr;
    p.replayssm_rawk           = rk_ptr;
    p.replayssm_g              = rg_ptr;
    p.replayssm_beta           = rb_ptr;
    p.replayssm_ring_indices   = ring_idx_ptr;
    p.replayssm_track_indices  = trk_idx_ptr;
    p.replayssm_steps_to_track = trk_step_ptr;
    p.replayssm_cache_len      = replay_L;
    p.replayssm_enabled        = has_replay ? 1u : 0u;
    p.conv_state_is_fp32       = conv_state_dtype_code;
    p.rec_state_is_bf16        = rec_state_dtype_code;
    p.stride_conv_slot         = stride_conv_slot;
    p.stride_rec_slot          = stride_rec_slot;
    p.stride_rawv_slot         = stride_rawv_slot;
    p.stride_rawk_slot         = stride_rawk_slot;
    p.stride_g_slot            = stride_g_slot;
    p.stride_beta_slot         = stride_beta_slot;
    p.stride_ext_gate_row      = stride_ext_gate_row;
    p.initial_state_source     = init_src_ptr;
    p.initial_state_indices    = init_idx_ptr;
    p.stride_init_slot         = stride_init_slot;
    p.stride_rec_step          = stride_rec_step;
    p.init_state_is_bf16       = init_state_dtype_code;
    p.rec_state_is_5d          = rec_state_is_5d ? 1u : 0u;
    p.a_log_is_bf16            = a_log_is_bf16 ? 1u : 0u;
    p.dt_bias_is_bf16          = dt_bias_is_bf16 ? 1u : 0u;
    p.norm_weight_is_bf16      = norm_weight_is_bf16 ? 1u : 0u;
    p.qkv_n_total              = qkv_n_total;
    p.qkv_head_offset          = qkv_head_offset;
    p.w_fb_n_total             = w_fb_n_total;
    p.w_fb_head_offset         = w_fb_head_offset;
    p.w_z_n_total              = w_z_n_total;
    p.w_z_head_offset          = w_z_head_offset;
    p.w_beta_n_pad_total       = w_beta_n_pad_total;
    p.w_beta_head_offset       = w_beta_head_offset;
    p.w_o_k_stride             = w_o_k_stride;
    p.conv_head_offset         = conv_head_offset;
    p.conv_weight_is_fp32      = conv_weight_is_fp32 ? 1u : 0u;
    p.conv_state_n_total       = conv_state_n_total;
    p.conv_state_head_offset   = conv_state_head_offset;
    p.conv_branch_stride_elems = conv_branch_stride_elems;
    p.w_gate_a                 = w_gate_a_ptr;
    p.w_gate_b                 = w_gate_b_ptr;
    p.ws_off_ga_tmp            = ws_layout.off_ga_tmp;
    p.gate_rank                = gate_rank;
    p.gate_a_is_nd             = gate_a_is_nd;
    p.gate_b_is_nd             = gate_b_is_nd;
    p.w_gate_b_n_total         = w_gate_b_n_total;
    p.w_gate_b_head_offset     = w_gate_b_head_offset;
    p.query_start_loc          = qstart_ptr;
    p.idx_i64_mask             = idx_i64_mask;
    p.conv_idx_len             = static_cast<uint32_t>(conv_state_indices.numel());
    p.ssm_idx_len              = static_cast<uint32_t>(ssm_state_indices.numel());
    p.init_idx_len             = init_idx_len;
    p.ring_idx_len             = ring_idx_len;
    p.track_idx_len            = trk_idx_len;
    p.conv_acc_len             = conv_acc_len;
    p.num_acc_len              = num_acc_len;
    p.query_start_loc_b        = qstart_b;
    p.conv_pool_size           = static_cast<uint32_t>(conv_state.size(0));
    p.rec_pool_size            = static_cast<uint32_t>(recurrent_state.size(0));
    p.init_pool_size           = init_pool_size;
    p.ring_pool_size           = ring_pool_size;
    p.hidden_2d_rows           = need_ragged_2d ? static_cast<uint32_t>(T_2d) : 0u;
    p.ext_gate_is_ragged_2d    = ext_gate_is_ragged_2d ? 1u : 0u;
    p.ext_gate_raw_2d_stride   = ext_gate_raw_2d_stride;
    p.hidden_raw_2d            = (has_tp || has_sg_src || need_ragged_2d) ? hidden_states.data_ptr() : nullptr;
    p.output_raw_2d            = (has_tp || has_sg_dst || need_ragged_2d) ? output.data_ptr() : nullptr;
    p.ext_gate_raw_2d          = ext_gate_is_ragged_2d ? ext_gate_raw_2d_ptr : nullptr;
    p.w_qkv_scale              = w_qkv_scale_ptr;
    p.w_fa_scale               = w_fa_scale_ptr;
    p.w_beta_scale             = w_beta_scale_ptr;
    p.w_o_scale                = w_o_scale_ptr;
    p.w_gate_a_scale           = w_ga_scale_ptr;
    p.hidden_scale             = (has_tp || has_sg_src)
                                     ? static_cast<const void *>(ws_base_u8 + ws_layout.off_x_scale)
                                     : ((!need_ragged_2d && hidden_is_prequant_fp8) ? hidden_scale_ptr : nullptr);
    p.hidden_scale_raw_2d      = ((has_tp || has_sg_src || need_ragged_2d) && hidden_is_prequant_fp8) ? hidden_scale_ptr : nullptr;
    p.ws_off_x_fp8             = ws_layout.off_x_fp8;
    p.ws_off_x_scale           = ws_layout.off_x_scale;
    p.ws_off_yg_fp8            = ws_layout.off_yg_fp8;
    p.ws_off_yg_scale          = ws_layout.off_yg_scale;
    p.w_o_k_offset             = w_o_k_offset;
    p.fb_is_nd                 = fb_is_nd ? 1u : 0u;
    p.hidden_is_prequant_fp8   = (has_tp || has_sg_src || hidden_is_prequant_fp8) ? 1u : 0u;
    p.mx_quant_scale_alg       = static_cast<uint32_t>(mx_quant_scale_alg);
    p.seq_gather_src           = sg_src_ptr;
    p.seq_gather_dst           = sg_dst_ptr;
    p.seq_pad_mask             = sg_pad_ptr;
    p.seq_out_zero_mask        = sg_out_zero_ptr;
    p.seq_gather_b_in          = static_cast<uint32_t>(has_tp ? (tp_world_size * B_local) : B_in);
    p.seq_gather_b_out         = static_cast<uint32_t>(B_out);
    p.seq_gather_flags         = ((has_tp || has_sg_src) && !hidden_is_prequant_fp8) ? megakda::MKDA_SG_SRC_IS_BF16 : 0u;
    p.seq_gather_reserved      = 0u;
    p.tp_peer_sym_ptrs         = tp_ptrs_dev;
    p.tp_epoch                 = tp_epoch_dev;
    p.tp_rank                  = static_cast<uint32_t>(tp_rank);
    p.tp_world_size            = static_cast<uint32_t>(tp_world_size);
    p.tp_b_local               = static_cast<uint32_t>(B_local);
    p.tp_b_out_local           = static_cast<uint32_t>(B_out_local);

    const uint32_t gate_mode = has_ext_gate
        ? megakda::GATE_MODE_EXT_PRECOMP
        : (has_lowrank_gate ? megakda::GATE_MODE_LOW_RANK_AB : megakda::GATE_MODE_FULL_Z);
    const aclError status = cce_launch_mega_kda_fwd_mode_ex(&p, gate_mode, weight_nd, weight_mxfp8, stream);
    TORCH_CHECK(status == ACL_SUCCESS, "cce::mega_recurrent_kda kernel launch failed: ", status);

    return output;
}

void commit_kda_replayssm_meta(
    at::Tensor &checkpoint_state,
    const at::Tensor & /*replayssm_rawv*/,
    const at::Tensor & /*replayssm_rawk*/,
    const at::Tensor & /*replayssm_g*/,
    const at::Tensor & /*replayssm_beta*/,
    const at::Tensor & /*ssm_state_indices*/,
    const at::Tensor & /*accept_lens*/,
    const c10::optional<at::Tensor> & /*ring_indices*/,
    const c10::optional<at::Tensor> & /*mamba_track_indices*/,
    const c10::optional<at::Tensor> & /*mamba_steps_to_track*/,
    int64_t /*null_block_id*/)
{
    const bool is_5d = (checkpoint_state.dim() == 5);
    TORCH_CHECK(is_5d || checkpoint_state.dim() == 4,
                "checkpoint_state must be [num_layers, R, N, 128, 128] or [R, N, 128, 128], got shape=",
                checkpoint_state.sizes());
    check_dtype_2(checkpoint_state, at::kFloat, at::kBFloat16, "checkpoint_state");
    TORCH_CHECK(checkpoint_state.size(is_5d ? 2 : 1) > 0 &&
                    checkpoint_state.size(is_5d ? 3 : 2) == 128 &&
                    checkpoint_state.size(is_5d ? 4 : 3) == 128,
                "checkpoint_state trailing dims must be [N>0, 128, 128], got shape=", checkpoint_state.sizes());
}

void commit_kda_replayssm_npu(
    at::Tensor &checkpoint_state,
    const at::Tensor &replayssm_rawv,
    const at::Tensor &replayssm_rawk,
    const at::Tensor &replayssm_g,
    const at::Tensor &replayssm_beta,
    const at::Tensor &ssm_state_indices,
    const at::Tensor &accept_lens,
    const c10::optional<at::Tensor> &ring_indices,
    const c10::optional<at::Tensor> &mamba_track_indices,
    const c10::optional<at::Tensor> &mamba_steps_to_track,
    int64_t null_block_id)
{
    TORCH_CHECK(is_npu_tensor(checkpoint_state), "checkpoint_state must be on NPU");
    const c10::Device device = checkpoint_state.device();
    check_no_grad_if_enabled(checkpoint_state, "checkpoint_state");
    check_dtype_3(checkpoint_state, at::kFloat, at::kBFloat16, at::kHalf, "checkpoint_state");
    const uint32_t state_dtype_code =
        (checkpoint_state.scalar_type() == at::kBFloat16) ? 1u :
        ((checkpoint_state.scalar_type() == at::kHalf) ? 2u : 0u);
    const bool state_is_bf16 = (state_dtype_code != 0u);
    check_nd_format(checkpoint_state, "checkpoint_state");
    check_32b_aligned(checkpoint_state, "checkpoint_state");
    check_same_npu(replayssm_rawv, device, "replayssm_rawv");
    check_same_npu(replayssm_rawk, device, "replayssm_rawk");
    check_same_npu(replayssm_g, device, "replayssm_g");
    check_same_npu(replayssm_beta, device, "replayssm_beta");
    check_nd_format(replayssm_rawv, "replayssm_rawv");
    check_nd_format(replayssm_rawk, "replayssm_rawk");
    check_nd_format(replayssm_g, "replayssm_g");
    check_nd_format(replayssm_beta, "replayssm_beta");
    check_32b_aligned(replayssm_rawv, "replayssm_rawv");
    check_32b_aligned(replayssm_rawk, "replayssm_rawk");
    check_32b_aligned(replayssm_g, "replayssm_g");
    check_32b_aligned(replayssm_beta, "replayssm_beta");
    check_no_grad_if_enabled(replayssm_rawv, "replayssm_rawv");
    check_no_grad_if_enabled(replayssm_rawk, "replayssm_rawk");
    check_no_grad_if_enabled(replayssm_g, "replayssm_g");
    check_no_grad_if_enabled(replayssm_beta, "replayssm_beta");
    check_same_npu(ssm_state_indices, device, "ssm_state_indices");
    check_same_npu(accept_lens, device, "accept_lens");

    const bool is_5d = (checkpoint_state.dim() == 5);
    TORCH_CHECK(is_5d || checkpoint_state.dim() == 4,
                "checkpoint_state must be [num_layers, R, N, 128, 128] or [R, N, 128, 128], got shape=",
                checkpoint_state.sizes());

    const int64_t num_layers = is_5d ? checkpoint_state.size(0) : 1;
    const int64_t R_state = checkpoint_state.size(is_5d ? 1 : 0);
    const int64_t N = checkpoint_state.size(is_5d ? 2 : 1);
    TORCH_CHECK(num_layers >= 0 && num_layers <= (1LL << 20), "num_layers out of bounds: ", num_layers);
    TORCH_CHECK(N > 0 && N <= 1024, "checkpoint_state N must be in [1, 1024], got ", N);
    TORCH_CHECK(checkpoint_state.size(is_5d ? 3 : 2) == 128 &&
                checkpoint_state.size(is_5d ? 4 : 3) == 128,
                "checkpoint_state trailing dims must be [128, 128], got shape=", checkpoint_state.sizes());
    TORCH_CHECK(checkpoint_state.stride(is_5d ? 4 : 3) == 1 &&
                checkpoint_state.stride(is_5d ? 3 : 2) == 128 &&
                checkpoint_state.stride(is_5d ? 2 : 1) == 128 * 128,
                "checkpoint_state inner [N, 128, 128] must be contiguous");

    const int64_t exp_rv_dim = is_5d ? 5 : 4;
    const int64_t exp_rb_dim = is_5d ? 4 : 3;
    check_dtype(replayssm_rawv, at::kBFloat16, "replayssm_rawv");
    check_dtype(replayssm_rawk, at::kBFloat16, "replayssm_rawk");
    check_dtype(replayssm_g, at::kFloat, "replayssm_g");
    check_dtype(replayssm_beta, at::kFloat, "replayssm_beta");
    TORCH_CHECK(replayssm_rawv.dim() == exp_rv_dim,
                "replayssm_rawv must be ", exp_rv_dim, "D to match checkpoint_state, got shape=", replayssm_rawv.sizes());
    TORCH_CHECK(replayssm_rawk.dim() == exp_rv_dim,
                "replayssm_rawk must be ", exp_rv_dim, "D to match checkpoint_state, got shape=", replayssm_rawk.sizes());
    TORCH_CHECK(replayssm_g.dim() == exp_rv_dim,
                "replayssm_g must be ", exp_rv_dim, "D to match checkpoint_state, got shape=", replayssm_g.sizes());
    TORCH_CHECK(replayssm_beta.dim() == exp_rb_dim,
                "replayssm_beta must be ", exp_rb_dim, "D to match checkpoint_state, got shape=", replayssm_beta.sizes());

    const int64_t r_dim = is_5d ? 1 : 0;
    const int64_t R_ring = replayssm_rawv.size(r_dim);
    const int64_t L = replayssm_rawv.size(is_5d ? 3 : 2);
    TORCH_CHECK(L > 0 && (L % 8) == 0 && L <= 64, "replayssm cache_len L must be a multiple of 8 in (0, 64]");
    TORCH_CHECK(replayssm_rawk.size(r_dim) == R_ring &&
                replayssm_g.size(r_dim) == R_ring &&
                replayssm_beta.size(r_dim) == R_ring,
                "ReplaySSM cache slot count R_ring must match across rawv/rawk/g/beta");
    TORCH_CHECK(replayssm_rawv.size(is_5d ? 2 : 1) == N && replayssm_rawv.size(is_5d ? 4 : 3) == 128 &&
                replayssm_rawk.size(is_5d ? 2 : 1) == N && replayssm_rawk.size(is_5d ? 3 : 2) == L &&
                replayssm_rawk.size(is_5d ? 4 : 3) == 128 &&
                replayssm_g.size(is_5d ? 2 : 1) == N && replayssm_g.size(is_5d ? 3 : 2) == L &&
                replayssm_g.size(is_5d ? 4 : 3) == 128 &&
                replayssm_beta.size(is_5d ? 2 : 1) == N && replayssm_beta.size(is_5d ? 3 : 2) == L,
                "ReplaySSM cache shapes inconsistent");
    // Enforce inner contiguity & 32B-aligned non-overlapping outer strides (prevents DMA fault & write races!)
    const int64_t d_d = exp_rv_dim - 1;
    const int64_t d_l = exp_rv_dim - 2;
    const int64_t d_n = exp_rv_dim - 3;
    TORCH_CHECK(replayssm_rawv.stride(d_d) == 1 && replayssm_rawv.stride(d_l) == 128 &&
                    replayssm_rawv.stride(d_n) == L * 128,
                "replayssm_rawv inner [N, L, 128] must be contiguous");
    TORCH_CHECK(replayssm_rawk.stride(d_d) == 1 && replayssm_rawk.stride(d_l) == 128 &&
                    replayssm_rawk.stride(d_n) == L * 128,
                "replayssm_rawk inner [N, L, 128] must be contiguous");
    TORCH_CHECK(replayssm_g.stride(d_d) == 1 && replayssm_g.stride(d_l) == 128 &&
                    replayssm_g.stride(d_n) == L * 128,
                "replayssm_g inner [N, L, 128] must be contiguous");
    TORCH_CHECK(replayssm_beta.stride(exp_rb_dim - 1) == 1 &&
                    replayssm_beta.stride(exp_rb_dim - 2) == L,
                "replayssm_beta inner [N, L] must be contiguous");
    const int64_t head_block = N * 128 * 128;
    const int64_t st_align_elems = state_is_bf16 ? 16 : 8;
    const int64_t st_slot_stride = checkpoint_state.stride(r_dim);
    const int64_t st_layer_stride = is_5d ? checkpoint_state.stride(0) : 0;
    TORCH_CHECK((R_state <= 1 || st_slot_stride >= head_block) &&
                    st_slot_stride >= 0 && (st_slot_stride % st_align_elems) == 0,
                "checkpoint_state slot stride must be non-overlapping and 32B-aligned");
    if (is_5d) {
        TORCH_CHECK(replayssm_rawv.size(0) == num_layers && replayssm_rawk.size(0) == num_layers &&
                    replayssm_g.size(0) == num_layers && replayssm_beta.size(0) == num_layers,
                    "ReplaySSM cache num_layers must match checkpoint_state");
        TORCH_CHECK((num_layers <= 1 || st_layer_stride >= head_block) &&
                        st_layer_stride >= 0 && (st_layer_stride % st_align_elems) == 0,
                    "checkpoint_state layer stride must be non-overlapping and 32B-aligned");
        if (num_layers > 1 && R_state > 1) {
            const __int128 layer_major_min =
                static_cast<__int128>(R_state - 1) * static_cast<__int128>(st_slot_stride) + head_block;
            const __int128 slot_major_min =
                static_cast<__int128>(num_layers - 1) * static_cast<__int128>(st_layer_stride) + head_block;
            TORCH_CHECK(static_cast<__int128>(st_layer_stride) >= layer_major_min ||
                            static_cast<__int128>(st_slot_stride) >= slot_major_min,
                        "5D checkpoint_state layer/slot strides overlap between distinct (layer, slot) entries");
        }
    }
    TORCH_CHECK(replayssm_rawv.stride(r_dim) >= 0 && (replayssm_rawv.stride(r_dim) % 16) == 0 &&
                replayssm_rawk.stride(r_dim) >= 0 && (replayssm_rawk.stride(r_dim) % 16) == 0 &&
                replayssm_g.stride(r_dim) >= 0 && (replayssm_g.stride(r_dim) % 8) == 0 &&
                replayssm_beta.stride(r_dim) >= 0 && (replayssm_beta.stride(r_dim) % 8) == 0,
                "ReplaySSM cache slot strides must be non-negative and 32B-aligned");
    if (is_5d) {
        TORCH_CHECK(replayssm_rawv.stride(0) >= 0 && (replayssm_rawv.stride(0) % 16) == 0 &&
                    replayssm_rawk.stride(0) >= 0 && (replayssm_rawk.stride(0) % 16) == 0 &&
                    replayssm_g.stride(0) >= 0 && (replayssm_g.stride(0) % 8) == 0 &&
                    replayssm_beta.stride(0) >= 0 && (replayssm_beta.stride(0) % 8) == 0,
                    "ReplaySSM cache layer strides must be non-negative and 32B-aligned");
    }

    uint32_t commit_i64_mask = 0u;
    check_dtype_2(ssm_state_indices, at::kInt, at::kLong, "ssm_state_indices");
    TORCH_CHECK(ssm_state_indices.is_contiguous(),
                "ssm_state_indices must be contiguous INT32/INT64 [B], got shape=", ssm_state_indices.sizes());
    if (ssm_state_indices.scalar_type() == at::kLong) {
        commit_i64_mask |= megakda::COMMIT_I64_SSM_IDX;
    }
    const int64_t B = ssm_state_indices.numel();
    TORCH_CHECK(B <= (1LL << 24), "commit_kda_replayssm B out of bounds: ", B);
    const int32_t null_block_id_i32 = check_i32_range(null_block_id, "null_block_id");
    check_dtype_2(accept_lens, at::kInt, at::kLong, "accept_lens");
    TORCH_CHECK(accept_lens.is_contiguous() && accept_lens.numel() == B,
                "accept_lens must be contiguous INT32/INT64 [B], got shape=", accept_lens.sizes());
    if (accept_lens.scalar_type() == at::kLong) {
        commit_i64_mask |= megakda::COMMIT_I64_ACCEPT_LEN;
    }

    const void *ring_ptr = nullptr;
    if (ring_indices.has_value() && ring_indices.value().defined()) {
        const auto &ri = ring_indices.value();
        check_same_npu(ri, device, "ring_indices");
        check_dtype_2(ri, at::kInt, at::kLong, "ring_indices");
        TORCH_CHECK(ri.is_contiguous() && ri.numel() == B,
                    "ring_indices must be contiguous INT32/INT64 [B], got shape=", ri.sizes());
        ring_ptr = ri.data_ptr();
        if (ri.scalar_type() == at::kLong) {
            commit_i64_mask |= megakda::COMMIT_I64_RING_IDX;
        }
    }
    const bool has_ti = mamba_track_indices.has_value() && mamba_track_indices.value().defined();
    const bool has_ts = mamba_steps_to_track.has_value() && mamba_steps_to_track.value().defined();
    TORCH_CHECK(has_ti == has_ts, "mamba_track_indices and mamba_steps_to_track must both be provided or None");
    const void *ti_ptr = nullptr;
    const void *ts_ptr = nullptr;
    if (has_ti) {
        const auto &ti = mamba_track_indices.value();
        const auto &ts = mamba_steps_to_track.value();
        check_same_npu(ti, device, "mamba_track_indices");
        check_same_npu(ts, device, "mamba_steps_to_track");
        check_dtype_2(ti, at::kInt, at::kLong, "mamba_track_indices");
        check_dtype_2(ts, at::kInt, at::kLong, "mamba_steps_to_track");
        TORCH_CHECK(ti.is_contiguous() && ti.numel() == B,
                    "mamba_track_indices must be contiguous INT32/INT64 [B], got shape=", ti.sizes());
        TORCH_CHECK(ts.is_contiguous() && ts.numel() == B,
                    "mamba_steps_to_track must be contiguous INT32/INT64 [B], got shape=", ts.sizes());
        ti_ptr = ti.data_ptr();
        ts_ptr = ts.data_ptr();
        if (ti.scalar_type() == at::kLong) {
            commit_i64_mask |= megakda::COMMIT_I64_TRACK_IDX;
        }
        if (ts.scalar_type() == at::kLong) {
            commit_i64_mask |= megakda::COMMIT_I64_TRACK_STEP;
        }
    }

    if (B == 0 || num_layers == 0) {
        return;
    }
    TORCH_CHECK(R_state > 0 && R_ring > 0,
                "checkpoint_state and replayssm cache pools must be non-empty when B > 0");

    const c10::DeviceGuard dev_guard(device);
    const int32_t dev_id = static_cast<int32_t>(device.index());
    const auto npu_stream = c10_npu::getCurrentNPUStream(device.index());
    const aclrtStream stream = npu_stream.stream();
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");
    const int32_t num_cores = cce_mega_kda_effective_ai_cores(dev_id, stream);

    aclmdlRICaptureStatus c_cap_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI c_cap_ri = nullptr;
    const bool c_is_capturing =
        (aclmdlRICaptureGetInfo(stream, &c_cap_status, &c_cap_ri) == ACL_SUCCESS) &&
        (c_cap_status != ACL_MODEL_RI_CAPTURE_STATUS_NONE);
    if (!c_is_capturing) {
    c10_npu::NPUCachingAllocator::recordStream(checkpoint_state.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(replayssm_rawv.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(replayssm_rawk.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(replayssm_g.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(replayssm_beta.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(ssm_state_indices.storage().data_ptr(), npu_stream);
    c10_npu::NPUCachingAllocator::recordStream(accept_lens.storage().data_ptr(), npu_stream);
    if (ring_ptr != nullptr) {
        c10_npu::NPUCachingAllocator::recordStream(ring_indices->storage().data_ptr(), npu_stream);
    }
    if (ti_ptr != nullptr) {
        c10_npu::NPUCachingAllocator::recordStream(mamba_track_indices->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(mamba_steps_to_track->storage().data_ptr(), npu_stream);
    }
    }  // !c_is_capturing

    megakda::CommitReplaySsmParams p{};
    p.checkpoint_state   = checkpoint_state.data_ptr();
    p.replayssm_rawv     = replayssm_rawv.data_ptr();
    p.replayssm_rawk     = replayssm_rawk.data_ptr();
    p.replayssm_g        = replayssm_g.data_ptr();
    p.replayssm_beta     = replayssm_beta.data_ptr();
    p.ssm_state_indices  = ssm_state_indices.data_ptr();
    p.accept_lens        = accept_lens.data_ptr();
    p.ring_indices       = ring_ptr;
    p.track_indices      = ti_ptr;
    p.steps_to_track     = ts_ptr;
    p.stride_state_layer = is_5d ? static_cast<uint64_t>(checkpoint_state.stride(0)) : 0ull;
    p.stride_state_slot  = static_cast<uint64_t>(checkpoint_state.stride(is_5d ? 1 : 0));
    p.stride_rawv_layer  = is_5d ? static_cast<uint64_t>(replayssm_rawv.stride(0)) : 0ull;
    p.stride_rawv_slot   = static_cast<uint64_t>(replayssm_rawv.stride(is_5d ? 1 : 0));
    p.stride_rawk_layer  = is_5d ? static_cast<uint64_t>(replayssm_rawk.stride(0)) : 0ull;
    p.stride_rawk_slot   = static_cast<uint64_t>(replayssm_rawk.stride(is_5d ? 1 : 0));
    p.stride_g_layer     = is_5d ? static_cast<uint64_t>(replayssm_g.stride(0)) : 0ull;
    p.stride_g_slot      = static_cast<uint64_t>(replayssm_g.stride(is_5d ? 1 : 0));
    p.stride_beta_layer  = is_5d ? static_cast<uint64_t>(replayssm_beta.stride(0)) : 0ull;
    p.stride_beta_slot   = static_cast<uint64_t>(replayssm_beta.stride(is_5d ? 1 : 0));
    p.num_layers         = static_cast<uint32_t>(num_layers);
    p.B                  = static_cast<uint32_t>(B);
    p.N                  = static_cast<uint32_t>(N);
    p.cache_len          = static_cast<uint32_t>(L);
    p.null_block_id      = null_block_id_i32;
    p.num_cores          = static_cast<uint32_t>(num_cores);
    p.state_is_bf16      = state_dtype_code;
    p.idx_i64_mask       = commit_i64_mask;

    const aclError status = cce_launch_commit_kda_replayssm(&p, stream);
    TORCH_CHECK(status == ACL_SUCCESS, "cce::commit_kda_replayssm kernel launch failed: ", status);
}

int64_t kda_tp_can_access_peer_impl(int64_t dev, int64_t peer)
{
    if (dev == peer) return 1;
    int32_t can = 0;
    const aclError rc = aclrtDeviceCanAccessPeer(&can, static_cast<int32_t>(dev), static_cast<int32_t>(peer));
    if (rc != ACL_SUCCESS) return -static_cast<int64_t>(rc);
    return static_cast<int64_t>(can);
}

int64_t kda_tp_enable_peer_access_impl(int64_t peer)
{
    return static_cast<int64_t>(aclrtDeviceEnablePeerAccess(static_cast<int32_t>(peer), 0u));
}

int64_t kda_tp_alloc_sym_impl(int64_t nbytes)
{
    TORCH_CHECK(nbytes > 0, "kda_tp_alloc_sym nbytes must be positive, got ", nbytes);
    void *ptr = nullptr;
    aclError rc = aclrtMalloc(&ptr, static_cast<size_t>(nbytes), ACL_MEM_MALLOC_HUGE_FIRST);
    TORCH_CHECK(rc == ACL_SUCCESS && ptr != nullptr, "kda_tp_alloc_sym aclrtMalloc failed rc=", rc);
    rc = aclrtMemset(ptr, static_cast<size_t>(nbytes), 0, static_cast<size_t>(nbytes));
    TORCH_CHECK(rc == ACL_SUCCESS, "kda_tp_alloc_sym aclrtMemset failed rc=", rc);
    return reinterpret_cast<int64_t>(ptr);
}

int64_t kda_tp_write_sym_header_impl(int64_t sym_ptr_i64, const at::Tensor &hdr_i64)
{
    TORCH_CHECK(sym_ptr_i64 != 0, "kda_tp_write_sym_header sym_ptr is null");
    at::Tensor h_cpu = hdr_i64.to(at::kCPU, at::kLong).contiguous();
    TORCH_CHECK(h_cpu.numel() == 16, "kda_tp_write_sym_header expects 16 int64 entries, got ", h_cpu.numel());
    const size_t nbytes = 16u * sizeof(int64_t);
    const aclError rc = aclrtMemcpy(
        reinterpret_cast<void *>(sym_ptr_i64), nbytes, h_cpu.data_ptr(), nbytes, ACL_MEMCPY_HOST_TO_DEVICE);
    return static_cast<int64_t>(rc);
}

int64_t kda_tp_free_sym_impl(int64_t ptr_i64)
{
    if (ptr_i64 == 0) return 0;
    return static_cast<int64_t>(aclrtFree(reinterpret_cast<void *>(ptr_i64)));
}

at::Tensor kda_tp_ipc_export_key_impl(int64_t ptr_i64, int64_t nbytes, int64_t flags)
{
    at::Tensor out = at::zeros({136}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    char *key = reinterpret_cast<char *>(out.data_ptr<uint8_t>());
    const aclError rc = aclrtIpcMemGetExportKey(
        reinterpret_cast<void *>(ptr_i64), static_cast<size_t>(nbytes), key, 128u, static_cast<uint64_t>(flags));
    const int32_t rc_i32 = static_cast<int32_t>(rc);
    std::memcpy(out.data_ptr<uint8_t>() + 128, &rc_i32, 4);
    return out;
}

int64_t kda_tp_ipc_set_import_pids_impl(const at::Tensor &key_t, const at::Tensor &pids_t)
{
    const at::Tensor k_cpu = key_t.to(at::kCPU, at::kByte).contiguous();
    const at::Tensor p_cpu = pids_t.to(at::kCPU, at::kInt).contiguous();
    const char *key = reinterpret_cast<const char *>(k_cpu.data_ptr<uint8_t>());
    const aclError rc = aclrtIpcMemSetImportPid(key, p_cpu.data_ptr<int32_t>(), static_cast<size_t>(p_cpu.numel()));
    return static_cast<int64_t>(rc);
}

at::Tensor kda_tp_ipc_import_key_impl(const at::Tensor &key_t, int64_t flags)
{
    const at::Tensor k_cpu = key_t.to(at::kCPU, at::kByte).contiguous();
    const char *key = reinterpret_cast<const char *>(k_cpu.data_ptr<uint8_t>());
    void *ptr = nullptr;
    const aclError rc = aclrtIpcMemImportByKey(&ptr, key, static_cast<uint64_t>(flags));
    at::Tensor out = at::zeros({2}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    out.data_ptr<int64_t>()[0] = static_cast<int64_t>(rc);
    out.data_ptr<int64_t>()[1] = reinterpret_cast<int64_t>(ptr);
    return out;
}

int64_t kda_tp_ipc_close_impl(const at::Tensor &key_t)
{
    const at::Tensor k_cpu = key_t.to(at::kCPU, at::kByte).contiguous();
    const char *key = reinterpret_cast<const char *>(k_cpu.data_ptr<uint8_t>());
    return static_cast<int64_t>(aclrtIpcMemClose(key));
}

int64_t kda_tp_get_effective_cores_impl(int64_t dev_arg)
{
    int32_t dev_id = static_cast<int32_t>(dev_arg);
    if (dev_id < 0) {
        TORCH_CHECK(aclrtGetDevice(&dev_id) == ACL_SUCCESS && dev_id >= 0,
                    "kda_tp_get_effective_cores: failed to query current NPU device");
    }
    const auto npu_stream = c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(dev_id));
    const aclrtStream stream = npu_stream.stream();
    TORCH_CHECK(stream != nullptr, "kda_tp_get_effective_cores: could not acquire current NPU stream");
    return static_cast<int64_t>(cce_mega_kda_effective_ai_cores(dev_id, stream));
}

at::Tensor kda_tp_query_dispatch_signature_impl(
    int64_t b_local,
    int64_t seq_len,
    int64_t num_heads,
    int64_t hidden_size,
    int64_t world_size,
    bool weight_nd,
    bool has_replayssm,
    bool rec_state_is_bf16,
    bool has_seq_gather,
    bool is_mxfp8,
    int64_t gate_rank,
    int64_t dev_arg)
{
    TORCH_CHECK(b_local > 0 && seq_len > 0 && num_heads > 0 && hidden_size > 0 && (hidden_size % 128) == 0 &&
                    world_size >= 1 && world_size <= 8 && gate_rank >= 0,
                "kda_tp_query_dispatch_signature: invalid shape/args (b_local=", b_local,
                ", seq_len=", seq_len, ", num_heads=", num_heads, ", hidden_size=", hidden_size,
                ", world_size=", world_size, ", gate_rank=", gate_rank, ")");

    int32_t dev_id = static_cast<int32_t>(dev_arg);
    if (dev_id < 0) {
        TORCH_CHECK(aclrtGetDevice(&dev_id) == ACL_SUCCESS && dev_id >= 0,
                    "kda_tp_query_dispatch_signature: failed to query current NPU device");
    }
    const auto npu_stream = c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(dev_id));
    const aclrtStream stream = npu_stream.stream();
    TORCH_CHECK(stream != nullptr, "kda_tp_query_dispatch_signature: could not acquire current NPU stream");

    const int32_t num_cores = cce_mega_kda_effective_ai_cores(dev_id, stream);
    const uint32_t B = static_cast<uint32_t>(b_local * world_size);
    const uint32_t S = static_cast<uint32_t>(seq_len);
    const uint32_t N = static_cast<uint32_t>(num_heads);
    const uint32_t H = static_cast<uint32_t>(hidden_size);
    const uint32_t P = N * megakda::HEAD_DIM;
    const uint32_t N_pad = megakda::mkda_ceil_align(N, megakda::FRACTAL_W);
    const bool has_tp = (world_size > 1);
    const bool has_lowrank_gate = (gate_rank > 0);

    const uint32_t runtime_flags = get_env_runtime_flags();
    const auto sc = megakda::plan_group_schedule(B, S, N, get_env_max_group_rows(), is_mxfp8);
    const uint32_t group_m_tiles = megakda::mkda_ceil_div(sc.group_b, sc.m_tile_seqs);
    const bool need_raw_qkv =
        (sc.num_slots > 1u) ||
        ((sc.num_groups == 1u) &&
         (megakda::use_bal28_single_group(group_m_tiles, sc.group_rows, N, runtime_flags) ||
          megakda::use_head_panel_stream_ws(group_m_tiles, B, S, N, runtime_flags)));
    const bool need_x_fp8_buf = is_mxfp8 && (has_seq_gather || has_tp);
    const bool need_out_packed_buf = (!has_tp) && has_seq_gather;
    const auto ws_layout = megakda::compute_workspace_layout(
        sc.group_rows, N, sc.num_slots, /*has_ext_gate=*/false, need_raw_qkv,
        static_cast<uint32_t>(gate_rank), /*ragged_rows=*/0u, H, /*ext_gate_is_ragged_2d=*/false,
        is_mxfp8, B * S, need_x_fp8_buf, need_out_packed_buf);

    uint32_t launch_flags = runtime_flags;
    if (sc.num_groups == 1u && sc.m_tile_seqs > 0u) {
        const uint32_t g_m_tiles = (sc.group_b + sc.m_tile_seqs - 1u) / sc.m_tile_seqs;
        const auto hp = megakda::plan_head_panel_stream(
            sc.num_groups, g_m_tiles, B, S, N, H, static_cast<uint32_t>(num_cores),
            runtime_flags, is_mxfp8, weight_nd);
        if (hp.enabled != 0u) {
            launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM;
        } else if (is_mxfp8 && has_lowrank_gate) {
            const bool use_fused_conv_g1_host = rec_state_is_bf16 && has_replayssm;
            const auto hp_dm = megakda::plan_head_panel_stream_dual_m(
                sc.num_groups, g_m_tiles, B, S, N, H, static_cast<uint32_t>(num_cores),
                runtime_flags, is_mxfp8, use_fused_conv_g1_host);
            if (hp_dm.enabled != 0u) {
                launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM_DUAL_M;
            }
        }
    } else if (sc.num_groups > 1u && sc.m_tile_seqs > 0u && is_mxfp8 && has_lowrank_gate) {
        const bool use_fused_conv_g1_host = rec_state_is_bf16 && has_replayssm;
        if (megakda::use_m384_multi_group_stream(
                sc.num_groups, sc.group_rows, B, S, N, H, static_cast<uint32_t>(num_cores),
                runtime_flags, is_mxfp8, use_fused_conv_g1_host, false, has_tp)) {
            launch_flags |= megakda::MKDA_FLAG_USE_HP_STREAM_DUAL_M;
        }
    }
    if (is_mxfp8 && has_replayssm && rec_state_is_bf16 &&
        static_cast<uint64_t>(B) * static_cast<uint64_t>(N) <= 768ull) {
        launch_flags |= megakda::MKDA_FLAG_STATE_L2_NORMAL;
    }

    megakda::MegaKdaParams sim{};
    sim.B = B;
    sim.S = S;
    sim.H = H;
    sim.N = N;
    sim.P = P;
    sim.N_pad = N_pad;
    sim.num_cores = static_cast<uint32_t>(num_cores);
    sim.group_b = sc.group_b;
    sim.group_rows = sc.group_rows;
    sim.num_groups = sc.num_groups;
    sim.num_slots = sc.num_slots;
    sim.m_tile_seqs = sc.m_tile_seqs;
    sim.m_tile_rows = sc.m_tile_rows;
    sim.runtime_flags = launch_flags;
    sim.replayssm_enabled = has_replayssm ? 1u : 0u;
    sim.rec_state_is_bf16 = rec_state_is_bf16 ? 1u : 0u;
    sim.conv_state_is_fp32 = 0u;
    sim.init_state_is_bf16 = 0u;
    sim.ext_gate_is_ragged_2d = 0u;

    const bool is_dm = is_mxfp8 && megakda::should_launch_stream_g1_dual_m(sim);
    const bool is_n12_mg = is_mxfp8 && has_lowrank_gate && is_dm && megakda::should_launch_n12_mg(sim);

    const uint64_t raw_slot_b = ((static_cast<uint64_t>(sc.group_rows) * 3ull * P * 2ull) + 511ull) & ~511ull;
    const uint64_t mat_b      = ((static_cast<uint64_t>(sc.group_rows) * P * 2ull) + 511ull) & ~511ull;
    const uint64_t beta_b     = ((static_cast<uint64_t>(sc.group_rows) * N_pad * 2ull) + 511ull) & ~511ull;
    const uint64_t yg_b       = (((static_cast<uint64_t>(sc.group_rows) * P) + 511ull) & ~511ull) +
                                (((static_cast<uint64_t>(sc.group_rows) * (P >> 5)) + 511ull) & ~511ull);
    constexpr uint64_t N12_CH0_SLOT_B = 768ull * (8192ull + 6144ull + 1024ull);
    const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * N12_CH0_SLOT_B;
    const bool ch0_ws_ok = (ws_layout.off_fa_tmp > ws_layout.off_raw_qkv) &&
                           ((ws_layout.off_fa_tmp - ws_layout.off_raw_qkv) >= need_bytes);

    const bool tp_g2_direct =
        has_tp && is_n12_mg && (b_local <= 64) && (sc.num_groups == 2u) && (sc.num_slots >= 2u) &&
        (N == 12u) && (sc.group_b <= 64u) && (S >= 2u) && ((S <= 6u) || (S == 8u && sc.group_b <= 32u)) &&
        has_replayssm && rec_state_is_bf16 && ch0_ws_ok;
    const bool tp_g4_s8_direct =
        has_tp && is_n12_mg && (!has_seq_gather) && (world_size == 8) && (b_local == 16) &&
        (sc.num_groups == 4u) && (sc.num_slots >= 2u) && (N == 12u) && (B == 128u) &&
        (sc.group_b == 32u) && (S == 8u) && (P == 1536u) && (H == 7168u) && (num_cores == 32) &&
        has_replayssm && rec_state_is_bf16 && ch0_ws_ok;
    const uint32_t bc0 = (sc.group_b < B) ? sc.group_b : B;
    const uint32_t bc1 = (B > sc.group_b) ? ((B - sc.group_b < sc.group_b) ? (B - sc.group_b) : sc.group_b) : 0u;
    const bool is_tp_fast =
        (N == 12u) &&
        (((B == 128u) && (bc0 == 64u) && (bc1 == 64u) && ((S == 6u) || (S == 4u))) ||
         ((B == 64u) && (bc0 == 32u) && (bc1 == 32u) && (S == 8u)));
    const bool use_tp_ilv =
        tp_g4_s8_direct ||
        (tp_g2_direct && is_tp_fast && ((b_local & 1) == 0) &&
         (static_cast<uint32_t>(num_cores) * 2u >= static_cast<uint32_t>(world_size) + 7u));
    const bool use_rc4_tilepipe =
        tp_g4_s8_direct ||
        (use_tp_ilv && (num_cores == 32) && (!has_seq_gather) &&
         (world_size == 8) && (P == 1536u) && (H == 7168u) &&
         (((b_local == 16) && ((S == 6u) || (S == 4u))) || ((b_local == 8) && (S == 8u))));
    const int64_t protocol_id = use_rc4_tilepipe ? 2 : (tp_g2_direct ? 1 : 0);

    at::Tensor out = at::zeros({10}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    int64_t *d = out.data_ptr<int64_t>();
    d[0] = static_cast<int64_t>(num_cores);
    d[1] = static_cast<int64_t>(B);
    d[2] = static_cast<int64_t>(sc.num_groups);
    d[3] = static_cast<int64_t>(sc.group_b);
    d[4] = is_dm ? 1 : 0;
    d[5] = is_n12_mg ? 1 : 0;
    d[6] = protocol_id;
    d[7] = use_tp_ilv ? 1 : 0;
    d[8] = use_rc4_tilepipe ? 1 : 0;
    d[9] = static_cast<int64_t>(launch_flags);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "mega_recurrent_kda("
        "Tensor hidden_states, "
        "Tensor qkv_projection_weight, "
        "Tensor decay_projection_a_weight, "
        "Tensor decay_projection_b_weight, "
        "Tensor beta_projection_weight, "
        "Tensor? output_gate_projection_weight, "
        "Tensor output_norm_weight, "
        "Tensor output_projection_weight, "
        "Tensor conv1d_weight, "
        "Tensor(a!) conv_state, "
        "Tensor(b!) recurrent_state, "
        "Tensor conv_state_indices, "
        "Tensor ssm_state_indices, "
        "Tensor? conv_num_accepted_tokens, "
        "Tensor? num_accepted_tokens, "
        "Tensor A_log, "
        "Tensor dt_bias, "
        "float scale, "
        "float lower_bound, "
        "float rms_norm_eps=1e-5, "
        "Tensor? output_gate=None, "
        "Tensor(c!)? replayssm_rawv=None, "
        "Tensor(d!)? replayssm_rawk=None, "
        "Tensor(e!)? replayssm_g=None, "
        "Tensor(f!)? replayssm_beta=None, "
        "Tensor? replayssm_ring_indices=None, "
        "Tensor? replayssm_track_indices=None, "
        "Tensor? replayssm_steps_to_track=None, "
        "int? pad_slot_id=None, "
        "Tensor? initial_state_source=None, "
        "Tensor? initial_state_indices=None, "
        "int? head_start=None, "
        "int? head_end=None, "
        "Tensor? output_gate_a_weight=None, "
        "Tensor? output_gate_b_weight=None, "
        "Tensor? query_start_loc=None, "
        "int? seq_len=None, "
        "Tensor? qkv_projection_weight_scale=None, "
        "Tensor? decay_projection_a_weight_scale=None, "
        "Tensor? beta_projection_weight_scale=None, "
        "Tensor? output_projection_weight_scale=None, "
        "Tensor? output_gate_a_weight_scale=None, "
        "Tensor? hidden_states_scale=None, "
        "int mx_quant_scale_alg=0, "
        "Tensor? seq_gather_src=None, "
        "Tensor? seq_gather_dst=None, "
        "Tensor? seq_pad_mask=None, "
        "Tensor? seq_out_zero_mask=None, "
        "Tensor(g!)? out=None, "
        "Tensor? tp_peer_sym_ptrs=None, "
        "int tp_rank=0, "
        "int tp_world_size=1, "
        "Tensor(h!)? tp_epoch=None) -> Tensor");
    m.def(
        "commit_kda_replayssm("
        "Tensor(a!) checkpoint_state, "
        "Tensor replayssm_rawv, "
        "Tensor replayssm_rawk, "
        "Tensor replayssm_g, "
        "Tensor replayssm_beta, "
        "Tensor ssm_state_indices, "
        "Tensor accept_lens, "
        "Tensor? ring_indices=None, "
        "Tensor? mamba_track_indices=None, "
        "Tensor? mamba_steps_to_track=None, "
        "int null_block_id=-1) -> ()");
    m.def("mega_kda_workspace_bytes(int B, int S, int N, bool has_ext_gate=False, int gate_rank=0, bool is_mxfp8=False, int H=0) -> int",
          &mega_kda_workspace_bytes_impl);
    m.def("mega_kda_cached_workspace_bytes() -> int", &mega_kda_cached_workspace_bytes_impl);
    m.def("mega_kda_clear_workspace_cache() -> ()", &mega_kda_clear_workspace_cache_impl);
    m.def("kda_tp_can_access_peer(int dev, int peer) -> int", &kda_tp_can_access_peer_impl);
    m.def("kda_tp_enable_peer_access(int peer) -> int", &kda_tp_enable_peer_access_impl);
    m.def("kda_tp_alloc_sym(int nbytes) -> int", &kda_tp_alloc_sym_impl);
    m.def("kda_tp_write_sym_header(int sym_ptr, Tensor hdr_i64) -> int", &kda_tp_write_sym_header_impl);
    m.def("kda_tp_free_sym(int ptr) -> int", &kda_tp_free_sym_impl);
    m.def("kda_tp_ipc_export_key(int ptr, int nbytes, int flags) -> Tensor", &kda_tp_ipc_export_key_impl);
    m.def("kda_tp_ipc_set_import_pids(Tensor key, Tensor pids) -> int", &kda_tp_ipc_set_import_pids_impl);
    m.def("kda_tp_ipc_import_key(Tensor key, int flags) -> Tensor", &kda_tp_ipc_import_key_impl);
    m.def("kda_tp_ipc_close(Tensor key) -> int", &kda_tp_ipc_close_impl);
    m.def("kda_tp_get_effective_cores(int dev=-1) -> int", &kda_tp_get_effective_cores_impl);
    m.def(
        "kda_tp_query_dispatch_signature("
        "int b_local, int seq_len, int num_heads, int hidden_size, int world_size, "
        "bool weight_nd=True, bool has_replayssm=True, bool rec_state_is_bf16=True, "
        "bool has_seq_gather=False, bool is_mxfp8=True, int gate_rank=128, int dev=-1) -> Tensor",
        &kda_tp_query_dispatch_signature_impl);
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("mega_recurrent_kda", &mega_recurrent_kda_npu);
    m.impl("commit_kda_replayssm", &commit_kda_replayssm_npu);
}

TORCH_LIBRARY_IMPL(cce, Meta, m)
{
    m.impl("mega_recurrent_kda", &mega_recurrent_kda_meta);
    m.impl("commit_kda_replayssm", &commit_kda_replayssm_meta);
}

#endif  // SGL_CPP_CCE_MEGA_KDA
