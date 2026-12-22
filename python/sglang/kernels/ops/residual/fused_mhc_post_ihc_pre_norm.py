"""Fused mHC Post + iHC Pre + FFN RMSNorm for Ascend (TileLang e4f18319, kernel c8d19c4).

One 16-row Cube tile is split across two AIVs. The 12-token schedule
uses rows 0..5 and 8..13. The long-sequence path pipelines three waves
across persistent workers with no grid-wide barriers.
"""

import ctypes as C
import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tilelang
import torch
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

__all__ = ["fused_mhc_post_ihc_pre_norm", "presplit_ihc_fn"]


@lru_cache(None)
def query(index):
    lib = C.CDLL("libascendcl.so")
    fn = lib.aclrtGetDeviceInfo
    fn.argtypes = [C.c_uint32, C.c_int, C.POINTER(C.c_int64)]
    fn.restype = C.c_int
    result = {}
    for attr, name in ((101, "ai_cores"), (102, "cube_cores"), (201, "vector_cores")):
        value = C.c_int64()
        rc = fn(index, attr, C.byref(value))
        if rc or value.value <= 0:
            raise RuntimeError(f"aclrtGetDeviceInfo({index},{attr}) returned {rc}, value {value.value}")
        result[name] = value.value
    return result


DECODE_SCHEDULES = ("hybrid", "cce", "cce_keep4")


@dataclass(frozen=True)
class Plan:
    tokens: int
    hidden: int
    cores: int
    block_m: int
    groups: int
    splits: int
    max_tiles: int
    resident: bool
    tile_h: int

    @property
    def persistent(self):
        return self.hidden == 7168 and self.cores == 32 and self.tokens >= 2048 and self.tokens % 512 == 0

    @property
    def fuse_split(self):
        return self.tokens in (16, 32, 64, 96, 128, 256) and self.hidden == 7168 and self.blocks == self.cores == 32

    def decode_schedule(self, schedule, gamma_fp32=False, clamp=None):
        """Allow full, evenly sharded groups with four to eight tokens per AIV."""
        if schedule not in DECODE_SCHEDULES:
            raise ValueError(f"unknown Decode schedule {schedule!r}")
        if (
            schedule == "hybrid" and self.fuse_split and self.resident
            and self.block_m in (8, 12) and self.groups * self.block_m == self.tokens
            and self.max_tiles * self.tile_h * self.splits == self.hidden
            and not gamma_fp32 and clamp is None
        ):
            return "hybrid"
        if not (self.fuse_split and self.block_m == 16 and self.tokens in (128, 256) and self.tile_h == 256):
            return "generic"
        if gamma_fp32 or clamp is not None:
            return "generic"
        if schedule == "cce_keep4" and self.tokens == 128:
            return "cce"
        return schedule

    @property
    def packed(self):
        # Exactly six rows per AIV, no tails. Fourteen 24x256 BF16 residual tiles
        # need 168 KiB. Use the first route of each row for the layer input.
        return self.block_m == 12 and self.tokens == 192 and self.hidden == 7168 and self.splits == 2

    @property
    def blocks(self):
        return self.groups * self.splits

    def columns(self, split):
        base, extra = divmod(self.hidden // self.tile_h, self.splits)
        start = split * base + min(split, extra)
        return self.tile_h * start, self.tile_h * (start + base + (split < extra))


@lru_cache(maxsize=128)
def select_plan(tokens, hidden, cores):
    """Match CCE's 16-then-12 search for its two BF16 schedules.

    The other shapes reuse the same math with a 128/256-wide tile. A grid
    spanning multiple waves has no global barriers: every group owns all H.
    """
    if tokens < 1 or hidden <= 0 or hidden % 128 or cores < 1:
        raise ValueError("expected positive tokens, H divisible by 128 and a positive Cube count")
    width = 128 if hidden % 256 else 256
    num_tiles = hidden // width
    if (hidden, cores) == (7168, 32) and tokens in (16, 32, 64, 128):
        # Distribute short sequences over all 32 Cube blocks without a
        # 28-way reduction. Prefer 4/8-row subtiles for vectorized gates.
        m = {16: 4, 32: 8, 64: 8, 128: 16}[tokens]
        groups = tokens // m
        splits = cores // groups
        return Plan(tokens, hidden, cores, m, groups, splits, (num_tiles + splits - 1) // splits, True, width)
    if 17 <= tokens <= 512 and hidden >= 1024 and width == 256:
        resident = tokens <= 128
        candidates = []
        for m in (16, 12):
            groups = (tokens + m - 1) // m
            if groups > cores:
                continue
            splits = min(num_tiles, cores // groups)
            tiles = (num_tiles + splits - 1) // splits
            if tiles <= (7 if resident else 28) and splits <= (16 if resident else 4):
                candidates.append(Plan(tokens, hidden, cores, m, groups, splits, tiles, resident, width))
        if candidates:
            return min(candidates, key=lambda p: p.block_m * p.max_tiles)

    groups = (tokens + 15) // 16
    splits = min(num_tiles, max(1, cores // groups), 32)
    tiles = (num_tiles + splits - 1) // splits
    # Each AIV caches at most 8192 H columns of layer input and gamma.
    if tiles * width > 8192:
        raise ValueError("H slice exceeds the per-AIV layer-input cache")
    return Plan(tokens, hidden, cores, 16, groups, splits, tiles, tiles * width <= 1792, width)


# The host adapter submits TileLang kernels on the current NPU stream.
# Keep its source here so the module can be copied by itself.
_HOST = r"""// Host only. Both the weight split and the fused NPU kernel come from TileLang.
// Enqueue the two launches together, on the same Torch NPU stream as the caller.
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <dlfcn.h>

namespace {
using at::Tensor;
using Optional = std::optional<Tensor>;
namespace py = pybind11;

struct Library {
    void* handle;
    void* entry;
    explicit Library(const std::string& path) : handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        TORCH_CHECK(handle, "TileLang dlopen failed: ", dlerror());
        entry = dlsym(handle, "call");
        if (!entry) {
            dlclose(handle);
            TORCH_CHECK(false, "TileLang library missing call()");
        }
    }
    Library(const Library&) = delete;
    ~Library() { dlclose(handle); }

    // The Python binding checks the pointer order in the generated C wrapper.
    template <typename... Args>
    int launch(Args... args) const {
        using Function = int (*)(Args...);
        return reinterpret_cast<Function>(entry)(args...);
    }
};

struct Runner {
    std::shared_ptr<Library> main, split;
    int64_t m, h, first;
    bool fp32, quant, fused;
    // Accessed with the GIL held. Never share scratch across streams or graphs.
    mutable Tensor cached;
    mutable aclrtStream last_stream = nullptr;

    Runner(const std::string& kernel_path, const std::string& split_path, int64_t m, int64_t h,
           int64_t first, bool fp32, bool quant, bool fused)
        : main(std::make_shared<Library>(kernel_path)),
          split(split_path.empty() ? nullptr : std::make_shared<Library>(split_path)),
          m(m), h(h), first(first), fp32(fp32), quant(quant), fused(fused) {}

    std::tuple<Tensor, Tensor, Tensor> run(
        const Tensor& x, const Tensor& res, const Tensor& post, const Tensor& comb,
        const Tensor& fn, const Tensor& scale, const Tensor& bias, const Tensor& gamma,
        const Optional& hi, const Optional& lo, const Optional& q, const Optional& sf) const {
        auto dev = x.device();
        TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1, "expected NPU input");
        auto check = [&](const Tensor& t, at::ScalarType dtype, const char* name) {
            TORCH_CHECK(t.device() == dev && t.is_contiguous() && t.scalar_type() == dtype,
                        "incorrect device, strides or dtype for ", name);
        };
        constexpr auto bf = at::kBFloat16, f = at::kFloat;
        check(x, bf, "x");
        check(res, bf, "residual");
        check(post, f, "post_mix");
        check(comb, f, "comb_mix");
        check(fn, f, "fn");
        check(scale, f, "hc_scale");
        check(bias, f, "hc_base");
        check(gamma, fp32 ? f : bf, "norm_weight");
        TORCH_CHECK(x.sizes().equals({m,h}) && res.sizes().equals({m,4,h}) &&
                    (post.sizes().equals({m,4}) || post.sizes().equals({m,4,1})) &&
                    comb.sizes().equals({m,4,4}) && gamma.sizes().equals({h}), "incorrect input shapes");
        TORCH_CHECK(fn.dim() == 2 && fn.size(0) >= 8 && fn.size(1) == 4*h &&
                    scale.dim() == 1 && scale.numel() >= 2 && bias.dim() == 1 && bias.numel() >= 8,
                    "incorrect projection shapes");
        TORCH_CHECK(hi.has_value() == !(split || fused) && lo.has_value() == hi.has_value(), "need both fn0 and fn1");
        if (hi) {
            check(*hi, bf, "fn0");
            check(*lo, bf, "fn1");
            TORCH_CHECK(hi->sizes().equals({8,4*h}) && lo->sizes().equals({8,4*h}), "incorrect split weights");
        }
        TORCH_CHECK(q.has_value() == quant && sf.has_value() == quant, "need both y_fp8 and y_sf");
        if (quant) {
            check(*q, at::kFloat8_e4m3fn, "y_fp8");
            check(*sf, at::kShort, "y_sf");
            TORCH_CHECK(q->sizes().equals({m,h}) && sf->sizes().equals({m,h/64}), "incorrect MXFP8 shapes");
        }
        c10::OptionalDeviceGuard guard(dev);
        auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream(false);
        auto opts = x.options();
        auto y = at::empty({m,h}, opts);
        auto mid = at::empty({m,4,h}, opts);
        auto next = at::empty({m,4,1}, opts.dtype(f));
        auto total = first + first / 8;
        auto size = total + (hi ? 0 : 32*h);
        Tensor scratch;
        if (c10_npu::isStreamCapturingMayInitCtx(stream)) {
            scratch = at::empty({size}, opts.dtype(f));
        } else {
            if (!cached.defined() || last_stream != stream || cached.device() != dev) {
                cached = at::empty({size}, opts.dtype(f));
                last_stream = stream;
            }
            scratch = cached;
        }
        auto cmd = [=, kernel=main, splitter=split, width=h, workspace=first, store_q=quant, inline_split=fused]() -> int {
            auto* w1 = scratch.data_ptr<float>();
            void* a = hi ? hi->data_ptr() : static_cast<void*>(w1 + total);
            void* b = lo ? lo->data_ptr() : static_cast<void*>(w1 + total + 16*width);
            if (splitter) {
                int rc = splitter->launch(fn.data_ptr(), a, b, stream);
                if (rc) return rc;
            }
            auto invoke = [&](auto... work) {
                auto run = [&](auto... extra) {
                    return kernel->launch(x.data_ptr(), res.data_ptr(), post.data_ptr(), comb.data_ptr(),
                                          a, b, scale.data_ptr(), bias.data_ptr(), gamma.data_ptr(),
                                          work..., y.data_ptr(), mid.data_ptr(), next.data_ptr(), extra..., stream);
                };
                if (inline_split) {
                    return store_q ? run(q->data_ptr(), sf->data_ptr(), fn.data_ptr()) : run(fn.data_ptr());
                }
                return store_q ? run(q->data_ptr(), sf->data_ptr()) : run();
            };
            return workspace ? invoke(w1, w1 + workspace) : invoke();
        };
        at_npu::native::OpCommand::RunOpApiV2("tilelang_mhc_post_ihc_pre_norm", cmd);
        return {y, mid, next};
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    py::class_<Runner>(mod, "Runner")
        .def(py::init<const std::string&, const std::string&, int64_t, int64_t, int64_t, bool, bool, bool>())
        .def("__call__", &Runner::run);
}
"""


@lru_cache(None)
def extension():
    import torch_npu
    from torch.utils.cpp_extension import get_default_build_root, load

    npu = Path(torch_npu.__file__).parent
    data = _HOST.encode()
    key = hashlib.sha256(data).hexdigest()
    cache = Path(os.getenv("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    folder = cache / "mhc_sources" / key
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "launch.cpp"
    if not src.is_file() or src.read_bytes() != data:
        tmp = src.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(src)
    return load(
        name="mhc_tilelang_host",
        sources=[str(src)],
        extra_include_paths=[str(npu / "include")],
        extra_cflags=["-O2", "-std=c++20"],
        extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", "-ldl"],
        with_cuda=False,
    )


def library(kernel, names):
    source = kernel.adapter.get_host_source()
    match = re.search(r"int call\(([^)]*)\)", source)
    params = match[1].split(",") if match else []
    actual = [p.split("=")[0].split()[-1].lstrip("*") for p in params]
    if actual != [*names.split(), "stream"] or not all("*" in p for p in params):
        raise RuntimeError(f"Unexpected TileLang pointer ABI: {params}")
    return kernel.adapter.lib._name


@lru_cache(256)
def runner(device, m, h, fp32, clamp, eps, rms, hc, mult, quant, presplit):
    with torch.npu.device(device):
        cores = query(device)["cube_cores"]
        plan = select_plan(m, h, cores)
        inline = plan.fuse_split and not presplit
        main = compile_main(plan, fp32, clamp, eps, rms, hc, mult, quant, inline)
        names = "x res post comb hi lo scale bias gamma"
        if plan.splits > 1:
            names += " w1 w2"
        names += " y mid nxt"
        if quant:
            names += " y_bytes y_sf"
        if inline:
            names += " fn_raw"
        main_path = library(main, names)
        split_path = "" if presplit or inline else library(compile_split(h, cores), "src hi lo")
        first = plan.blocks * 256 if plan.splits > 1 else 0
        return extension().Runner(main_path, split_path, m, h, first, fp32, quant, inline)



# Manual events give each live DMA buffer its own region, as in the CCE offsets.
# As in CCE, vdiv sites explicitly select the hardware SFU instruction.
MANUAL = {"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True}


# CCE kL2StoreNotAllocClean is numeric mode 4. At mainline e4f1831 the
# DSL string "notalloc_clean" maps to 5, so use the literal CCE value.
STORE_OUTPUT = 4
# A process uses one schedule for compilation, correctness checks and profiling.
DECODE_SCHEDULE = os.getenv("MHC_DECODE_SCHEDULE", "hybrid")
LAUNCHER = os.getenv("MHC_LAUNCHER", "torch")
BACKEND = os.getenv("MHC_BACKEND", "cython" if LAUNCHER == "torch" else "tvm_ffi")
if LAUNCHER == "torch":
    if BACKEND != "cython":
        raise ValueError("The Torch NPU command adapter requires the TileLang cython backend")


def make_split(hidden, cores):
    """Give every AIV two equal transfers for H=7168 on a 32-Cube DT."""
    size = 32 * hidden
    workers = 2 * cores
    chunk = 1792 if (hidden, cores) == (7168, 32) else 1024
    chunks = size // chunk

    @T.prim_func
    def split(src: T.Tensor((size,), "float32"), hi: T.Tensor((size,), "bfloat16"), lo: T.Tensor((size,), "bfloat16")):
        with T.Kernel(workers) as v:
            x = T.alloc_shared((chunk,), "float32")
            a = T.alloc_shared((chunk,), "bfloat16")
            b = T.alloc_shared((chunk,), "bfloat16")
            T.annotate_buffer_versions({x: 2, a: 2, b: 2})
            for i in T.Pipelined((chunks + workers - 1 - v) // workers, num_stages=2):
                pos = (i * workers + v) * chunk
                T.copy(src[pos : pos + chunk], x, l2_cache_ctrl="normal_lv")
                with T.SimdVF():
                    mask32 = S.pset(32)
                    mask16 = S.pset(16)
                    for j in T.serial(chunk // 64):
                        f = S.vld(x[j * 64])
                        high = S.vcvt(f, "bfloat16", mask32)
                        high_fp = S.vcvt(high, "float32", mask16)
                        rem = S.vsub(f, high_fp)
                        low = S.vcvt(rem, "bfloat16", mask32)
                        S.vsts(a[j * 64], high, mask32, "PK_B32")
                        S.vsts(b[j * 64], low, mask32, "PK_B32")
                T.copy(a, hi[pos : pos + chunk], l2_cache_ctrl="normal_lv")
                T.copy(b, lo[pos : pos + chunk], l2_cache_ctrl="normal_lv")

    return split


def _w1_shape(plan, compact):
    if compact:
        # Keep the original allocation. Each sub-block reserves P*8 rows.
        return (plan.groups, 2, plan.splits * 8, 16)
    return (plan.groups, plan.splits, 2, 8, 16)


def make_main(
    plan,
    gamma_fp32=False,
    clamp=None,
    norm_eps=1e-6,
    rms_eps=1e-5,
    hc_eps=1e-6,
    post_mult=2.0,
    quant=False,
    fuse_split=False,
    *,
    hold=9,
    decode_schedule=DECODE_SCHEDULE,
):
    M, H, B, G, P = plan.tokens, plan.hidden, plan.block_m, plan.groups, plan.splits
    pipeline = plan.persistent and not gamma_fp32 and clamp is None
    vector_gates = M == G * B and (plan.fuse_split or (B == 12 and P in (2, 4)))
    schedule = plan.decode_schedule(decode_schedule, gamma_fp32, clamp)
    cce_decode = schedule in ("cce", "cce_keep4")
    keep_four = schedule == "cce_keep4"
    # The CCE control normalizes each 256-column tile separately, even for BF16.
    dense_y = not cce_decode and vector_gates and (plan.resident or (schedule == "hybrid" and not plan.resident)) and not quant and H // plan.tile_h == P * plan.max_tiles
    packed_rows = plan.packed
    A, L, resident = B // 2, plan.max_tiles, plan.resident or packed_rows
    route_stride = 4 if packed_rows else 1
    rows = 4 * A if packed_rows else 32
    K = plan.tile_h
    base, rem = divmod(H // K, P)
    if fuse_split and not plan.fuse_split:
        raise ValueError("inline split needs a full 32-block decode grid")
    part = 32 * H // (2 * G * P) if fuse_split else 0
    cube_decode = schedule == "hybrid"
    # At T=96 each AIV owns six rows. The two 8-column weight planes fit
    # in one 16-column MAD just as they do for the eight-row T=128 path.
    pair_96 = M == 96 and plan.fuse_split and not gamma_fp32 and clamp is None
    pair_projection = not cce_decode and (pair_96 or (M in (16, 32, 128) and plan.fuse_split and not gamma_fp32 and clamp is None) or cube_decode)
    # Each resident hybrid grid stores seven contiguous output tiles per row.
    dense_q = cube_decode and quant and resident and L * K * P == H
    preload = cube_decode and resident and L == 7
    # Channel-major W1. Up to six tokens fit in one 256-byte vector
    # (8 projection values per token and one sum per token). For eight
    # tokens append 16 FP32 slots, keeping both transfers aligned.
    compact_w1 = preload
    w1_rows = 5 if A == 8 else 4
    w1_shape = (G, 2, P * 8, 16) if compact_w1 else (G, P, 2, 8, 16)
    linear_w2 = preload or (plan.fuse_split and P % 2 == 0 and not gamma_fp32 and clamp is None and not cce_decode)
    # BF16 can queue all four distinct input slots together. For a
    # quantized output keep two requests behind the first Post.
    resident_presplit_q = preload and not fuse_split and quant
    # Keep the four-slot weight ring for the six-row BF16 hot path.
    # For the other resident grids the three input tiles, seven
    # weight tiles and both projection inputs fit in L1 together.
    retain_tiles = preload and not (A == 6 and not quant and not fuse_split)
    # The pre-split path can send NZ before accumulating the final squares.
    # With inline splitting keep the reduction fused. Give the last Post
    # a separate VF for six or more rows per AIV, preserving the four-row loop.
    deliver_before_square = preload and not fuse_split
    peel_last_post = preload and (not fuse_split or A >= 6)
    # Begin the head store while normalizing disjoint tail columns.
    early_y = dense_y and (preload or not resident)
    early_q = dense_q and (preload or not fuse_split)
    # Keep the pre-split schedule. The inline path writes five tiles first.
    q_head = (5 if fuse_split else 4) if early_q else L
    y_head = (4 if resident else 8) if early_y else L
    q_offset = q_head * K if early_q else 0
    li_shape = (A, L, K) if dense_q else (8, L, K) if dense_y else (1 if packed_rows else L, 8, K)
    # Native grants one MXFP8 slot per resident tile and four on the streaming path.
    qslots = (L if resident else 4) if cce_decode and quant else 2
    q_shape = (A, L, K) if dense_q else (qslots, 8, K)
    reuse_qslots = not (cce_decode and resident)
    # Prefill reuses the first half of its paired input slot for the
    # singleton. L1 holds nine resident and two streaming weight tiles.
    weight_slots = L if retain_tiles else 4 if cube_decode else 2
    if not 1 <= hold <= 9:
        raise ValueError("Prefill permits at most 9 persistent weight tiles")
    hold = 0 if cube_decode else hold
    # Native issues a high and low MAD for each of the four 256-column routes.
    # The ordinary-weight T96 MXFP8 kernel can use a single K=1024 MAD
    # per H tile. Rotate L0 banks by tile when there is just one K step.
    # The Cube Post operands share L0 with the projection pair.
    wide_96 = pair_96 and fuse_split and quant and not cube_decode
    post_groups = (A + 3) // 4 if cube_decode else 2
    sub_rows = post_groups * 16
    short_post = cube_decode and A < 8
    hide_split = cube_decode and resident and fuse_split
    mad_k = 4 * K if wide_96 else K if cce_decode else 2 * K
    k_steps = 4 * K // mad_k
    # On the 14-tile decode path, slots 0 and 1 retain the last pair.
    # The other four slots are reused as two contiguous 512-column reads.
    paired_pre = cube_decode and not resident and L == 14 and K == 256
    R = 6 if paired_pre or keep_four else (L if resident else 2)
    # After h=13 the six-slot ring holds h=10..13 in slots 4,5,0,1.
    # Only 2 and 3 are free for the ten 256-column rereads in cce_keep4.
    read_base = 2 if keep_four else 0
    gamma_type = "float32" if gamma_fp32 else "bfloat16"
    enabled = clamp is not None
    limit = float(clamp) if enabled else 1.0
    if not limit > 0:
        raise ValueError("soft_clamp_limit must be positive")
    # GM weights are views of [8,4,H]. Route is the batch dimension of ND2NZ.
    wshape = (4, 8, H)
    wstride = (H, 4 * H, 1)

    @T.macro
    def load_weights(hi, lo, wh, wl, slot, col):
        # The last split can be one tile shorter when H/K is uneven.
        T.assume(col >= 0 and col + K <= H)
        T.copy(hi[:, :, col : col + K], wh[slot, :, :8, :], l2_cache_ctrl="normal_lv")
        if pair_projection:
            T.copy(lo[:, :, col : col + K], wh[slot, :, 8:, :], l2_cache_ctrl="normal_lv")
        else:
            T.copy(lo[:, :, col : col + K], wl[slot, :, :8, :], l2_cache_ctrl="normal_lv")
        T.ascend_set_flag("MTE2_MTE1", slot + 4)

    @T.macro
    def load_inputs(x, res, xu, ru, row, n, col, slot, rb):
        T.assume(col >= 0 and col + K <= H)
        T.copy(x[row : row + n, col : col + K], xu[slot, :n, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")
        T.copy(res[row * 4 : (row + n) * 4, col : col + K], ru[rb, : n * 4, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")
        T.ascend_set_flag("MTE2_V", 3 if pipeline else slot)

    @T.macro
    def post_pack(xu, ru, pm, cm, nz, ss, slot, rb, n, it, defer_square=False):
        # Each pass loads 128 BF16 values, then computes even/odd FP32 lanes.
        with T.SimdVF():
            f = S.pset(32)
            b = S.pset(16)
            for t in T.serial(n):
                sq = S.alloc_var("float32")
                sq = S.vdup(T.float32(0), "float32")
                # Both halves reuse each row of mixing coefficients. Keep the
                # four route stores and the reduction in the original order.
                for half in (T.unroll(K // 128, explicit=True) if (pipeline or cube_decode) else T.serial(K // 128)):
                    off = half * 128
                    xx = S.vld(xu[slot, t, off])
                    xe = S.vcvt(xx, "float32", b, part=0)
                    xo = S.vcvt(xx, "float32", b, part=1)
                    re = S.alloc_local((4,), "float32")
                    ro = S.alloc_local((4,), "float32")
                    for k in T.unroll(4, explicit=True):
                        rr = S.vld(ru[rb, t * 4 + k, off])
                        re[k] = S.vcvt(rr, "float32", b, part=0)
                        ro[k] = S.vcvt(rr, "float32", b, part=1)
                    for j in T.serial(4):
                        p = S.vld(pm[t, j], "BRC_B32")
                        ae = S.alloc_var("float32")
                        ao = S.alloc_var("float32")
                        ae = S.vmul(xe, p)
                        ao = S.vmul(xo, p)
                        for k in T.unroll(4, explicit=True):
                            c = S.vld(cm[t, k * 4 + j], "BRC_B32")
                            S.vmula(ae, re[k], c)
                            S.vmula(ao, ro[k], c)
                        be = S.alloc_var("bfloat16")
                        bo = S.alloc_var("bfloat16")
                        be = S.vcvt(ae, "bfloat16", f, part=0)
                        bo = S.vcvt(ao, "bfloat16", f, part=1)
                        if enabled:
                            one = S.vdup(T.float32(1), "float32")
                            low = S.vdup(T.float32(-20), "float32")
                            high = S.vdup(T.float32(20), "float32")
                            rounded_e = S.vcvt(be, "float32", b, part=0)
                            ze = S.vmuls(rounded_e, T.float32(1.0 / limit))
                            rounded_o = S.vcvt(bo, "float32", b, part=1)
                            zo = S.vmuls(rounded_o, T.float32(1.0 / limit))
                            capped_e = S.vmin(ze, high)
                            bounded_e = S.vmax(low, capped_e)
                            neg_e = S.vmuls(bounded_e, T.float32(-2))
                            ee = S.vexp(neg_e)
                            capped_o = S.vmin(zo, high)
                            bounded_o = S.vmax(low, capped_o)
                            neg_o = S.vmuls(bounded_o, T.float32(-2))
                            eo = S.vexp(neg_o)
                            numerator_e = S.vsub(one, ee)
                            denominator_e = S.vadd(one, ee)
                            tanh_e = S.vdiv(numerator_e, denominator_e, precision="ftz_true")
                            ce = S.vmuls(tanh_e, T.float32(limit))
                            numerator_o = S.vsub(one, eo)
                            denominator_o = S.vadd(one, eo)
                            tanh_o = S.vdiv(numerator_o, denominator_o, precision="ftz_true")
                            co = S.vmuls(tanh_o, T.float32(limit))
                            be = S.vcvt(ce, "bfloat16", f, part=0)
                            bo = S.vcvt(co, "bfloat16", f, part=1)
                        if not defer_square:
                            ye = S.vcvt(be, "float32", b, part=0)
                            # PART_ODD places the rounded BF16 in bits 31:16
                            # of each zeroed word. Reuse this exact FP32 value.
                            if (pipeline or cube_decode) and not enabled:
                                yo = T.reinterpret(bo, "float32x64")
                            else:
                                yo = S.vcvt(bo, "float32", b, part=1)
                        by = S.vsel(be, bo, f)
                        S.vsts(ru[rb, t * 4 + j, off], by, b, "NORM_B16")
                        S.vsstb(by, nz[0 if cube_decode else slot, t, j * K + off], T.int32(9 << 16), b)
                        if not defer_square:
                            S.vmula(sq, ye, ye)
                            S.vmula(sq, yo, yo)
                if not defer_square:
                    reduced = S.alloc_var("float32")
                    reduced = S.vcadd(sq)
                    if it != 0:
                        prev_square = S.vld(ss[t], "BRC_B32")
                        reduced = S.vadd(reduced, prev_square)
                    S.vsts(ss[t], reduced, f, "ONEPT_B32")

    @T.macro
    def pre_apply(ru, gates, li, sums, n, first_tile, count, delta=0, contiguous=False):
        with T.SimdVF():
            b = S.pset(16)
            f = S.pset(32)
            for t in T.serial(n):
                sq = S.alloc_var("float32")
                sq = S.vdup(T.float32(0), "float32")
                pre = S.alloc_local((4,), "float32")
                for k in T.unroll(4, explicit=True):
                    pre[k] = S.vld(gates[t, k + 4], "BRC_B32")
                for step in (T.unroll(count, explicit=True) if pipeline else T.serial(count)):
                    tile = first_tile + step
                    rb = tile % 2 if pipeline else (tile if resident else tile % 2)
                    if pipeline and contiguous:
                        rb = 1
                    elif paired_pre:
                        rb = delta if contiguous else step + delta
                    elif keep_four:
                        rb = delta
                    for half in T.serial(K // 128):
                        off = half * 128
                        src_off = step * K + off if contiguous else off
                        ae = S.alloc_var("float32")
                        ao = S.alloc_var("float32")
                        r0 = S.vld(ru[rb, t * 4, src_off])
                        r0e = S.vcvt(r0, "float32", b, part=0)
                        ae = S.vmul(r0e, pre[0])
                        r0o = S.vcvt(r0, "float32", b, part=1)
                        ao = S.vmul(r0o, pre[0])
                        for k in T.unroll(1, 4, explicit=True):
                            r = S.vld(ru[rb, t * 4 + k, src_off])
                            re_k = S.vcvt(r, "float32", b, part=0)
                            S.vmula(ae, re_k, pre[k])
                            ro_k = S.vcvt(r, "float32", b, part=1)
                            S.vmula(ao, ro_k, pre[k])
                        be = S.vcvt(ae, "bfloat16", f, part=0)
                        bo = S.vcvt(ao, "bfloat16", f, part=1)
                        packed_input = S.vsel(be, bo, f)
                        if pipeline:
                            S.vsts(li[((first_tile + delta) % 32) // 2, t, step * K + off], packed_input, b, "NORM_B16")
                        elif dense_y or dense_q:
                            S.vsts(li[t, tile, off], packed_input, b, "NORM_B16")
                        else:
                            S.vsts(li[tile, t * route_stride, off], packed_input, b, "NORM_B16")
                        ye = S.vcvt(be, "float32", b, part=0)
                        # PART_ODD places the rounded BF16 in bits 31:16
                        # of each zeroed word. Reuse this exact FP32 value.
                        if (pipeline or cube_decode) and not enabled:
                            yo = T.reinterpret(bo, "float32x64")
                        else:
                            yo = S.vcvt(bo, "float32", b, part=1)
                        S.vmula(sq, ye, ye)
                        S.vmula(sq, yo, yo)
                red = S.alloc_var("float32")
                red = S.vcadd(sq)
                if first_tile != 0:
                    prev_rms = S.vld(sums[t], "BRC_B32")
                    red = S.vadd(red, prev_rms)
                S.vsts(sums[t], red, f, "ONEPT_B32")

    @T.macro
    def normalize_columns(li, gw, inv, n, begin, end):
        mask = S.pset(16)
        mask32 = S.pset(32)
        for j in T.serial(begin * (K // 128), end * (K // 128)):
            off = j % (K // 128) * 128
            tile = j // (K // 128)
            if gamma_fp32:
                ge, go = S.vld2(gw[j * 128], "DINTLV_B32")
            else:
                weight = S.vld(gw[j * 128])
                ge = S.vcvt(weight, "float32", mask, part=0)
                go = S.vcvt(weight, "float32", mask, part=1)
            for t in T.serial(n):
                pos = S.vdup(T.int32(t), "int32")
                gain = S.vselr(inv, pos)
                z = S.vld(li[t, tile, off])
                ze = S.vcvt(z, "float32", mask, part=0)
                zo = S.vcvt(z, "float32", mask, part=1)
                ye = S.vmul(S.vmul(ze, gain), ge)
                yo = S.vmul(S.vmul(zo, gain), go)
                be = S.vcvt(ye, "bfloat16", mask32, part=0)
                bo = S.vcvt(yo, "bfloat16", mask32, part=1)
                by = S.vsel(be, bo, mask32)
                S.vsts(li[t, tile, off], by, mask, "NORM_B16")

    @T.macro
    def normalize_tile(li, gw, sums, qbuf, sfbuf, tile, n, delta, inv):
        slot = (tile + delta) % 32 if pipeline else tile
        # Reuse the rounded BF16 registers for the y store and quantization.
        f = S.pset(32)
        b = S.pset(16)
        we = S.alloc_local((K // 128,), "float32")
        wo = S.alloc_local((K // 128,), "float32")
        for j in T.unroll(K // 128, explicit=True):
            col = tile * K + j * 128
            if gamma_fp32:
                even_w, odd_w = S.vld2(gw[col], "DINTLV_B32")
                we[j] = even_w
                wo[j] = odd_w
            else:
                w = S.vld(gw[col])
                we[j] = S.vcvt(w, "float32", b, part=0)
                wo[j] = S.vcvt(w, "float32", b, part=1)
        if quant:
            # The two original BF16 registers contain up to eight 32-value groups.
            byte_mask = S.pset(8)
            out_mask = S.pset(8, "PAT_ALL" if K == 256 else "PAT_VL128")
            abs_mask = S.vdup(T.uint16(0x7FFF), "uint16")
            finite_bias = S.vdup(T.uint16(0xFC1F), "uint16")
            special_bias = S.vdup(T.uint16(127), "uint16")
            max_exp = S.vdup(T.uint16(254), "uint16")
            lanes = T.reinterpret(S.vci(0, "int16"), "uint16x128")
            groups = S.vshrs(lanes, 4, b)
            # Accumulate all tiles into a single 256-byte aligned scale row.
            lo = T.uint16(tile * (K // 64))
            ge_lo = S.vcmps(lanes, lo, b, op="ge")
            sf_mask = S.vcmps(lanes, T.uint16((tile + 1) * (K // 64)), ge_lo, op="lt")
            indices = S.vsub(lanes, S.vdup(lo, "uint16"), b)
            sf_index = S.vand(indices, S.vdup(T.uint16(127), "uint16"), b)
        for t in T.serial(n):
            if dense_q:
                gain = S.vselr(inv, S.vdup(T.int32(t), "int32"))
            else:
                gain = S.vld(sums[t], "BRC_B32")
            by = S.alloc_local((K // 128,), "bfloat16")
            for j in T.unroll(K // 128, explicit=True):
                if pipeline:
                    z = S.vld(li[slot // 2, t, (tile % 2) * K + j * 128])
                elif dense_q:
                    z = S.vld(li[t, tile, j * 128])
                else:
                    z = S.vld(li[slot, t * route_stride, j * 128])
                ze = S.vcvt(z, "float32", b, part=0)
                zo = S.vcvt(z, "float32", b, part=1)
                ne = S.vmul(ze, gain, f)
                no = S.vmul(zo, gain, f)
                ye = S.vmul(ne, we[j], f)
                yo = S.vmul(no, wo[j], f)
                be = S.vcvt(ye, "bfloat16", f, part=0)
                bo = S.vcvt(yo, "bfloat16", f, part=1)
                by[j] = S.vsel(be, bo, f)
                if pipeline:
                    S.vsts(li[slot // 2, t, (tile % 2) * K + j * 128], by[j], b, "NORM_B16")
                elif dense_q:
                    S.vsts(li[t, tile, j * 128], by[j], b, "NORM_B16")
                else:
                    S.vsts(li[slot, t * route_stride, j * 128], by[j], b, "NORM_B16")
            if quant:
                even, odd = S.vdintlv(by[0], by[K // 128 - 1])
                ae = S.vand(T.reinterpret(even, "uint16x128"), abs_mask, b)
                ao = S.vand(T.reinterpret(odd, "uint16x128"), abs_mask, b)
                amax = S.vcgmax(S.vmax(ae, ao, b), b)
                special = S.vcmps(amax, T.uint16(0x7F80), b, op="ge")
                bias = S.vsel(special_bias, finite_bias, special)
                floored = S.vmaxs(amax, T.uint16(0x38E0), b)
                exponent = S.vshrs(S.vadd(floored, bias, b), 7, b)
                packed = T.reinterpret(S.vpack(exponent), "uint16x128")
                placed = S.vselr(packed, sf_index)
                S.vsts(sfbuf[t, 0], T.reinterpret(placed, "int16x128"), sf_mask, "NORM_B16")
                inverse = S.vshls(S.vsub(max_exp, exponent, b), 7, b)
                scale = S.vselr(T.reinterpret(inverse, "bfloat16x128"), groups)
                even_scaled = S.vmul(even, scale, b)
                odd_scaled = S.vmul(odd, scale, b)
                e0 = S.vcvt(even_scaled, "float32", b, part=0)
                o0 = S.vcvt(odd_scaled, "float32", b, part=0)
                e1 = S.vcvt(even_scaled, "float32", b, part=1)
                o1 = S.vcvt(odd_scaled, "float32", b, part=1)
                q0 = S.vcvt(e0, "float8_e4m3fn", byte_mask, part=0)
                q1 = S.vcvt(o0, "float8_e4m3fn", byte_mask, part=1)
                q2 = S.vcvt(e1, "float8_e4m3fn", byte_mask, part=2)
                q3 = S.vcvt(o1, "float8_e4m3fn", byte_mask, part=3)
                q01 = S.vor(T.reinterpret(q0, "uint8x256"), T.reinterpret(q1, "uint8x256"), byte_mask)
                q23 = S.vor(T.reinterpret(q2, "uint8x256"), T.reinterpret(q3, "uint8x256"), byte_mask)
                value = S.vor(q01, q23, byte_mask)
                if pipeline:
                    S.vsts(qbuf[t, (tile % 2) * K], value, out_mask, "NORM_B8")
                elif dense_q:
                    S.vsts(qbuf[t, tile, 0], value, out_mask, "NORM_B8")
                else:
                    S.vsts(qbuf[tile % qslots, t, 0], value, out_mask, "NORM_B8")

    @T.macro
    def normalize(li, gw, sums, qbuf, sfbuf, tile, n, delta=0):
        with T.SimdVF():
            normalize_tile(li, gw, sums, qbuf, sfbuf, tile, n, delta, 0)

    @T.macro
    def load_post_inputs(res, x, row, col, rv, xv, inp):
        T.assume(col >= 0 and col + K <= H)
        T.copy(res[row // B, :, :sub_rows, col : col + K], rv[inp, :, :, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")
        T.copy(x[row // B, :16, col : col + K], xv[inp, :, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")

    @T.macro
    def load_full_post_inputs(res, x, row, col, values, inp):
        T.assume(col >= 0 and col + K <= H)
        T.copy(res[row * 4 : (row + B) * 4, col : col + K], values[inp, :64, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")
        T.copy(x[row : row + B, col : col + K], values[inp, 64:, :], l2_cache_ctrl="normal_lv" if resident_presplit_q else "notalloc_keep")

    @T.macro
    def cube_post_and_project(x, res, hi, lo, wave, row, coeff, values, a1, wh, hi_tiles, a0, bh, acc, ru, origin=0):
        # One 16x32 matrix mixes each group of four tokens. The right
        # operand concatenates 16 residual rows and the block's 16 x rows.
        # The latter are identical for both sub-blocks.
        left = T.alloc_l0a((post_groups * 2, 3, 16, 32), "bfloat16")
        right = T.alloc_l0b((2, 32, K), "bfloat16")
        mixed = T.alloc_l0c((2, 16, K), "float32")
        if short_post:
            # View each AIV's token group as a separate matrix. ND2NZ pads
            # its last partial four-token group inside L1, never in GM.
            res = T.view(res, (G, 2, A * 4, H))
            x = T.view(x, (G, B, H))
            rv = T.alloc_l1((3 if retain_tiles else 2, 2, sub_rows, K), "bfloat16")
            xv = T.alloc_l1((3 if retain_tiles else 2, 16, K), "bfloat16")
        # The first Cube Post reads only activations. Start the DMA before
        # initializing the matrix pipeline. In the inline path, the projection
        # still waits for both AIVs to finish splitting the weights.
        if hide_split or resident_presplit_q:
            if short_post:
                load_post_inputs(res, x, row, origin + K, rv, xv, 0)
            else:
                load_full_post_inputs(res, x, row, origin + K, values, 0)
            T.ascend_set_flag("MTE2_MTE1", 0)
            if hide_split:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 3)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 19)
        for e in T.unroll(2, explicit=True):
            T.ascend_set_flag("M_MTE1", e)
            T.ascend_set_flag("M_MTE1", e + 2)
            T.ascend_set_flag("FIX_M", e + 2)
        for h in T.serial(L + 1):
            s = h % 2
            if h < L:
                col = origin + h * K
                # Decode sends the even tiles to Vector. The Prefill
                # schedule below uses a separate Post split. Cube
                # projects all tiles in their original order.
                period = 2 if cube_decode else 1
                inp = h // period if retain_tiles else (h // period) % 2
                if pipeline:
                    # 4i and 4i+1 share a 512-wide DMA. 4i+2 is on AIV.
                    # h=4i+3 reuses the first 256 columns of the 4i/4i+1
                    # input tile. Only the first half must have left L1.
                    # The 40 KiB saved can pin one more projection tile.
                    pair = (h // 2) % 2
                    if s == 0:
                        if h > 0:
                            T.ascend_wait_flag("MTE1_MTE2", 1 - pair)
                        T.assume(col + 2 * K <= H)
                        if pair == 0:
                            T.copy(res[row * 4 : (row + B) * 4, col : col + 2 * K],
                                   values[0, :64, :], l2_cache_ctrl="notalloc_keep")
                            T.copy(x[row : row + B, col : col + 2 * K],
                                   values[0, 64:, :], l2_cache_ctrl="notalloc_keep")
                        else:
                            T.copy(res[row * 4 : (row + B) * 4, col + K : col + 2 * K],
                                   values[0, :64, :K], l2_cache_ctrl="notalloc_keep")
                            T.copy(x[row : row + B, col + K : col + 2 * K],
                                   values[0, 64:, :K], l2_cache_ctrl="notalloc_keep")
                        T.ascend_set_flag("MTE2_MTE1", pair)
                elif not cube_decode or (
                    (s == 0 and h + 1 < L and (not (hide_split or resident_presplit_q) or h > 0)) if preload else s == 1
                ):
                    # The prologue may already have filled slot 0. Reuse
                    # the same MTE2_MTE1 flag, once per Post activation tile.
                    src_col = col + K if preload else col
                    if not retain_tiles and h >= period * 2:
                        T.ascend_wait_flag("MTE1_MTE2", inp)
                    if short_post:
                        load_post_inputs(res, x, row, src_col, rv, xv, inp)
                    else:
                        load_full_post_inputs(res, x, row, src_col, values, inp)
                    T.ascend_set_flag("MTE2_MTE1", inp)
                if h >= hold + weight_slots:
                    T.ascend_wait_flag("MTE1_MTE2", 4 + h % weight_slots)
                if wave == 0 or h >= hold:
                    ws = h % weight_slots if cube_decode else T.if_then_else(
                        h < hold, T.min(h + weight_slots, hold + weight_slots - 1), h % weight_slots
                    )
                    T.assume(col >= 0 and col + K <= H)
                    T.copy(hi[:, :, col : col + K], wh[ws, :, :8, :], l2_cache_ctrl="normal_lv")
                    T.copy(lo[:, :, col : col + K], wh[ws, :, 8:, :], l2_cache_ctrl="normal_lv")
                    T.ascend_set_flag("MTE2_MTE1", 4 + s)
                if (h % 4 != 2 if pipeline else not cube_decode or s == 1):
                    if pipeline:
                        if h % 4 != 1:
                            T.ascend_wait_flag("MTE2_MTE1", pair)
                    else:
                        T.ascend_wait_flag("MTE2_MTE1", inp)
                    for sub in T.unroll(2, explicit=True):
                        if h == period - 1:
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 9 + 16 * sub)
                        if h >= period * 2 and not (cube_decode and resident):
                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + inp + 16 * sub)
                        for g in T.unroll(post_groups, explicit=True):
                            i = (sub * post_groups + g) * 16
                            T.ascend_wait_flag("M_MTE1", g + 2)
                            for r in T.unroll(3, explicit=True):
                                if h == period - 1:
                                    T.copy(coeff[i : i + 16, r * 32 : (r + 1) * 32], left[sub * post_groups + g, r, :, :])
                            if pipeline:
                                if pair == 0:
                                    T.copy(values[0, i : i + 16, s * K : (s + 1) * K], right[g, :16, :], l0_pitch=K // 16)
                                    if sub == 0:
                                        T.copy(values[0, 64:, s * K : (s + 1) * K], right[g, 16:, :], l0_pitch=K // 16)
                                else:
                                    T.copy(values[0, i : i + 16, :K], right[g, :16, :], l0_pitch=K // 16)
                                    if sub == 0:
                                        T.copy(values[0, 64:, :K], right[g, 16:, :], l0_pitch=K // 16)
                            elif short_post:
                                T.copy(rv[inp, sub, g * 16 : (g + 1) * 16, :], right[g, :16, :], l0_pitch=K // 16)
                                if sub == 0:
                                    T.copy(xv[inp, :, :], right[g, 16:, :], l0_pitch=K // 16)
                            else:
                                T.copy(values[inp, i : i + 16, :], right[g, :16, :], l0_pitch=K // 16)
                                if sub == 0:
                                    T.copy(values[inp, 64:, :], right[g, 16:, :], l0_pitch=K // 16)
                            T.ascend_set_flag("MTE1_M", g + 2)
                            T.ascend_wait_flag("MTE1_M", g + 2)
                            T.ascend_wait_flag("FIX_M", g + 2)
                            for r in T.unroll(3, explicit=True):
                                T.gemm(left[sub * post_groups + g, r, :, :], right[g, :, :], mixed[g, :, :], clear_accum=(r == 0))
                            T.ascend_set_flag("M_MTE1", g + 2)
                            T.ascend_set_flag("M_FIX", g + 2)
                            T.ascend_wait_flag("M_FIX", g + 2)
                            T.copy(
                                mixed[g, :, :],
                                ru[h % R if cube_decode else s, g * 16 : (g + 1) * 16, :],
                                annotations={"sub_blockid": sub},
                            )
                            T.ascend_set_flag("FIX_M", g + 2)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", ((inp % 2) if retain_tiles else inp) + 16 * sub)
                    if pipeline:
                        if h % 4 == 0 or (h % 4 == 3 and h + 1 < L):
                            T.ascend_set_flag("MTE1_MTE2", pair)
                    elif not retain_tiles and h + 2 * period < L:
                        T.ascend_set_flag("MTE1_MTE2", inp)

            # Project the preceding tile once both AIVs have packed
            # their rows. High and low weights share a single GEMM.
            if h > 0:
                prev = 1 - s
                prev_weight = (h + weight_slots - 1) % weight_slots
                read_slot = (
                    prev_weight if cube_decode else T.max(
                        0, T.min(hold + weight_slots - 1, T.if_then_else(h <= hold, h + weight_slots - 1, prev_weight))
                    )
                )
                # Projection weights are independent of either Vector's
                # packed rows. Fill L0B and release L1 before waiting for A.
                if preload:
                    T.ascend_wait_flag("MTE2_MTE1", 4 + prev)
                    for k in T.unroll(2, explicit=True):
                        T.ascend_wait_flag("M_MTE1", k)
                        T.copy(hi_tiles[read_slot, :, k * mad_k : (k + 1) * mad_k], bh[k, :, :])
                    if h + weight_slots - 1 < L:
                        T.ascend_set_flag("MTE1_MTE2", 4 + prev_weight)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 4 + prev)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 20 + prev)
                if not preload and (wave == 0 or h > hold):
                    T.ascend_wait_flag("MTE2_MTE1", 4 + prev)
                for k in T.unroll(2, explicit=True):
                    kb = k % 2
                    if not preload:
                        T.ascend_wait_flag("M_MTE1", kb)
                    T.copy(a1[prev, :, k * mad_k : (k + 1) * mad_k], a0[kb, :, :])
                    if not preload:
                        T.copy(hi_tiles[read_slot, :, k * mad_k : (k + 1) * mad_k], bh[kb, :, :])
                    T.ascend_set_flag("MTE1_M", kb)
                    T.ascend_wait_flag("MTE1_M", kb)
                    T.gemm(a0[kb, :, :], bh[kb, :, :], acc, transpose_B=True, clear_accum=((h - 1) * 2 + k == 0))
                    T.ascend_set_flag("M_MTE1", kb)
                if not preload and h + weight_slots - 1 < L and h > hold:
                    T.ascend_set_flag("MTE1_MTE2", 4 + prev_weight)
                if h + 1 < L:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 6 + prev)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 22 + prev)
        for e in T.unroll(2, explicit=True):
            T.ascend_wait_flag("M_MTE1", e + 2)
            T.ascend_wait_flag("FIX_M", e + 2)

    @T.macro
    def make_coeff(pm, cm, coeff, sid):
        # Each half of a 32-column matrix row has one group of nonzeros.
        # Encode the residual mix and x coefficient as three BF16 planes
        # so that the three Cube products accumulate in FP32.
        sparse = T.alloc_shared((sub_rows, 96), "bfloat16")
        T.annotate_layout({sparse: make_ascend_compact_nz_layout(sparse)})
        with T.SimdVF():
            # Four rows of one NZ column block occupy 64 adjacent BF16
            # elements. Decode encodes all four output routes together.
            f = S.pset(32) if cube_decode or pipeline else S.pset(32, "PAT_VL16")
            b = S.pset(16)
            lanes = S.vci(0, "int32")
            if cube_decode or pipeline:
                tile_col = S.vand(lanes, S.vdup(T.int32(15), "int32"))
                route = S.vshrs(lanes, 4)
                group = S.vshrs(tile_col, 2)
                post_vec = S.vld(pm[0, 0])
            else:
                group = S.vshrs(lanes, 2)
            row = S.vand(lanes, S.vdup(T.int32(3), "int32"))
            twice = S.vadd(row, row)
            col = S.vadd(twice, twice)
            zero = S.vdup(T.float32(0), "float32")
            for g in T.serial(post_groups):
                submatrix = S.vld(cm[g * 4, 0])
                for r in T.serial(4 if cube_decode or pipeline else 16):
                    i = g * 16 + (r * 4 if cube_decode or pipeline else r)
                    if cube_decode or pipeline:
                        m = S.vcmps(group, r, f, op="eq")
                        mi = S.vadd(S.vadd(col, route), S.vdup(T.int32(r * 16), "int32"))
                        pi = S.vadd(route, S.vdup(T.int32(i), "int32"))
                        p = S.vselr(post_vec, pi)
                        one = S.vcmps(tile_col, sid * A + g * 4 + r, f, op="eq")
                    else:
                        m = S.vcmps(group, r // 4, f, op="eq")
                        mi = S.vadd(col, S.vdup(T.int32((r // 4) * 16 + r % 4), "int32"))
                        p = S.vld(pm[i // 4, i % 4], "BRC_B32")
                        one = S.vcmps(lanes, sid * 8 + i // 4, f, op="eq")
                    sel = S.vselr(submatrix, mi)
                    z0 = S.vsel(sel, zero, m)
                    z1 = S.vsel(p, zero, one)
                    for k in T.unroll(2, explicit=True):
                        value = S.alloc_var("float32")
                        if k == 0:
                            value = z0
                        else:
                            value = z1
                        for j in T.unroll(3, explicit=True):
                            half = S.vcvt(value, "bfloat16", f)
                            S.vsts(sparse[i, j * 32 + k * 16], half, f, "PK_B32")
                            if j < 2:
                                value = S.vsub(value, S.vcvt(half, "float32", b), f)
        T.ascend_set_flag("V_MTE3", 4)
        T.ascend_wait_flag("V_MTE3", 4)
        T.dual_copy(sparse, coeff)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 9 + 16 * sid)

    if pipeline:
        workers = plan.cores
        waves = G // workers

        @T.prim_func
        def main(
            x: T.Tensor((M, H), "bfloat16"),
            res: T.Tensor((4 * M, H), "bfloat16"),
            post: T.Tensor((M, 4), "float32"),
            comb: T.Tensor((M, 16), "float32"),
            hi: T.StridedTensor(wshape, wstride, "bfloat16"),
            lo: T.StridedTensor(wshape, wstride, "bfloat16"),
            scale: T.Tensor((2,), "float32"),
            bias: T.Tensor((8,), "float32"),
            gamma: T.Tensor((H,), gamma_type),
            w1: T.Tensor((G, P, 2, 8, 16), "float32"),
            w2: T.Tensor((G, P, 2, 16), "float32"),
            y: T.Tensor((M, H), "bfloat16"),
            mid: T.Tensor((M * 4, H), "bfloat16"),
            nxt: T.Tensor((M, 4), "float32"),
            y_bytes: T.Tensor((M, H), "uint8"),
            y_sf: T.Tensor((M, H // 64), "int16"),
            fn_raw: T.Tensor((32 * H,), "float32"),
        ):
            with T.Kernel(workers) as block:
                coeff = T.alloc_l1((64, 96), "bfloat16")
                values = T.alloc_l1((1, 80, 2 * K), "bfloat16")
                a1 = T.alloc_l1((2, 16, 4 * K), "bfloat16")
                wh = T.alloc_l1((11, 4, 16, K), "bfloat16")
                a0 = T.alloc_l0a((2, 16, mad_k), "bfloat16")
                bh = T.alloc_l0b((2, 16, mad_k), "bfloat16")
                acc = T.alloc_l0c((16, 16), "float32")
                raw = T.alloc_shared((16, 16), "float32")
                ru = T.alloc_shared((4, rows, K), "bfloat16")
                ru_pairs = T.view(ru, (2, rows, 2 * K))
                nz = T.alloc_shared((1, 9, 4 * K), "bfloat16")
                T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
                pm = T.alloc_shared((16, 4), "float32")
                cm = T.alloc_shared((8, 16), "float32")
                sc = T.alloc_shared((8,), "float32")
                bs = T.alloc_shared((64,), "float32")
                gw = T.alloc_shared((L * K,), gamma_type)
                ss = T.alloc_shared((64,), "float32")
                gates = T.alloc_shared((8, 8), "float32")
                sums = T.alloc_shared((64,), "float32")
                xu = T.alloc_shared((1, 8, K), "bfloat16")
                li = T.alloc_shared((16, 8, 2 * K), "bfloat16")

                qbuf = T.alloc_shared((8, 2 * K), "uint8")
                sfbuf = T.alloc_shared((8, 128), "int16")

                gain = T.alloc_shared((64,), "float32")
                hi_tiles = T.view(wh, (11, 16, 4 * K))
                with T.Cube():
                    for wave in T.serial(waves):
                        group = block + wave * workers
                        cube_post_and_project(
                            x, res, hi, lo, wave, group * B, coeff, values, a1, wh, hi_tiles, a0, bh, acc, ru
                        )
                        # The two tail tiles do not signal intra-wave reuse.
                        # Finish both L1 consumers before the next MTE2 prologue.
                        T.ascend_set_flag("MTE1_MTE2", 6)
                        T.ascend_wait_flag("MTE1_MTE2", 6)
                        T.ascend_wait_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 1)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.dual_copy(acc, raw[:8, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 24)

                with T.Vector() as sid:
                    T.copy(scale, sc[:2], l2_cache_ctrl="normal_lv")
                    T.copy(bias, bs[:8], l2_cache_ctrl="normal_lv")
                    T.copy(gamma, gw, l2_cache_ctrl="normal_lv")
                    # Wave w packs post(w), applies gates to mid(w-1), and
                    # normalizes the layer input of w-2. A 32-slot ring holds
                    # 28 tiles and four spares for outstanding output transfers.
                    # Drain the two delayed stages after the last Cube wave.
                    for wave in T.serial(waves + 2):
                        row = (block + wave * workers) * B + sid * A
                        prev = row - workers * B
                        older = prev - workers * B
                        if wave < waves:
                            T.copy(post[row : row + 8, :], pm[:8, :], l2_cache_ctrl="normal_lv")
                            T.copy(comb[row : row + 8, :], cm, l2_cache_ctrl="normal_lv")
                            T.ascend_set_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE2_V", 0)
                            make_coeff(pm, cm, coeff, sid)
                        for h in T.serial(L):
                            s = h % 2
                            col = h * K
                            if wave > 0 and wave <= waves and s == 0 and h < L - 2:
                                if h >= 2:
                                    T.ascend_wait_flag("V_MTE2", 0)
                                T.assume(col + 2 * K <= H)
                                T.copy(mid[prev * 4 : (prev + 8) * 4, col : col + 2 * K],
                                       ru_pairs[1, :, :], l2_cache_ctrl="notalloc_keep")
                                T.ascend_set_flag("MTE2_V", 1)
                            if wave < waves:
                                if h % 4 == 1:
                                    T.ascend_wait_flag("MTE3_MTE2", 2)
                                    load_inputs(x, res, xu, ru, row, 8, col + K, 0, 0)
                                if h > 0:
                                    T.ascend_wait_flag("MTE3_V", 3)
                                if h % 4 == 2:
                                    T.ascend_wait_flag("MTE2_V", 3)
                                    post_pack(xu, ru, pm, cm, nz, ss, 0, 0, 8, h)
                                else:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_V", s + 16 * sid)
                                    with T.SimdVF():
                                        f = S.pset(32)
                                        b = S.pset(16)
                                        for t in T.serial(8):
                                            sq = S.alloc_var("float32")
                                            sq = S.vdup(T.float32(0), "float32")
                                            for i in T.serial(8):
                                                vals = S.vld(ru[s, t * 4 + i // 2, (i % 2) * 128])
                                                S.vsstb(vals, nz[0, t, i * 128], T.int32(9 << 16), b)
                                                even = S.vcvt(vals, "float32", b, part=0)
                                                odd = S.vcvt(vals, "float32", b, part=1)
                                                S.vmula(sq, even, even)
                                                S.vmula(sq, odd, odd)
                                            reduced = S.alloc_var("float32")
                                            reduced = S.vcadd(sq)
                                            if h != 0:
                                                reduced = S.vadd(reduced, S.vld(ss[t], "BRC_B32"))
                                            S.vsts(ss[t], reduced, f, "ONEPT_B32")
                                T.ascend_set_flag("V_MTE3", s)
                                T.ascend_wait_flag("V_MTE3", s)
                                if h >= 2:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 + s + sid * 16)
                                T.dual_copy(nz[0, :8, :], a1[s, :, :])
                                if h + 1 < L:
                                    T.ascend_set_flag("MTE3_V", 3)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + s + 16 * sid)
                                T.copy(
                                    ru[s, :, :],
                                    mid[row * 4 : (row + 8) * 4, h * K : (h + 1) * K],
                                    l2_cache_ctrl="normal_lv",
                                )
                                if h % 4 == 0:
                                    T.ascend_set_flag("MTE3_MTE2", 2)
                                elif h + 2 < L:
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2 + s + 16 * sid)

                            if wave >= 2:
                                # Spread normalization over both tiles and release one
                                # 512-column DMA once the second half is ready.
                                # Ring order is 26, 27, 0, ..., 25. Use the physical tile
                                # index for gamma, quantization scales and both outputs.
                                phys = (h + L - 2) % L
                                out_col = phys * K
                                old_offset = ((wave - 2) * L) % 32
                                if h >= 2 and s == 0:
                                    T.ascend_wait_flag("MTE3_V", 4)
                                normalize(li, gw, gain, qbuf, sfbuf, phys, 8, old_offset + h - phys + 32)
                                if s == 1:
                                    old_slot = ((h + old_offset) % 32) // 2
                                    T.ascend_set_flag("V_MTE3", 1)
                                    T.ascend_wait_flag("V_MTE3", 1)
                                    T.assume(out_col >= K and out_col + K <= H)
                                    T.copy(
                                        li[old_slot, :, :], y[older : older + 8, out_col - K : out_col + K],
                                        l2_cache_ctrl=STORE_OUTPUT,
                                    )
                                    if quant:
                                        T.copy(
                                            qbuf, y_bytes[older : older + 8, out_col - K : out_col + K],
                                            l2_cache_ctrl=STORE_OUTPUT,
                                        )
                                    if h + 2 < L:
                                        T.ascend_set_flag("MTE3_V", 4)
                            if wave > 0 and wave <= waves and s == 1 and h < L - 2:
                                # Pair 0 is already in the ring. MTE2 reads both tiles
                                # before signalling V, and V releases both slots at once.
                                T.ascend_wait_flag("MTE2_V", 1)
                                pre_apply(ru_pairs, gates, li, sums, 8, h + 1, 2, ((wave - 1) * L) % 32, True)
                                if h + 4 < L:
                                    T.ascend_set_flag("V_MTE2", 0)
                        if wave >= 2 and quant:
                            T.copy(sfbuf[:, : H // 64], y_sf[older : older + 8, :], l2_cache_ctrl=STORE_OUTPUT)
                        if wave > 0 and wave <= waves:
                            with T.SimdVF():
                                total = S.alloc_var("float32")
                                local_sum = S.vld(sums[0])
                                rows_mask = S.pset(32, "PAT_VL8")
                                total = S.vsel(local_sum, S.vdup(T.float32(0), "float32"), rows_mask)
                                mean = S.vmuls(total, T.float32(1 / H))
                                one_rms = S.vdup(T.float32(1), "float32")
                                norm_square = S.vadds(mean, T.float32(norm_eps))
                                norm_rms = S.vsqrt(norm_square)
                                inv = S.vdiv(one_rms, norm_rms, precision="ftz_true")
                                S.vsts(gain[0], inv)
                        if wave < waves:
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 8 + sid * 16)
                            with T.SimdVF():
                                pre_mask = S.pset(32, "PAT_VL4")
                                lanes = S.vci(0, "int32")
                                col8 = S.vand(lanes, S.vdup(T.int32(7), "int32"))
                                order = S.vxor(lanes, S.vdup(T.int32(4), "int32"))
                                top = S.vld(raw[0, 0])
                                lo_rows = S.vld(raw[4, 0])
                                high_ix = S.vand(lanes, S.vdup(T.int32(24), "int32"))
                                start_ix = S.vadd(S.vadd(high_ix, high_ix), col8)
                                low_ix = S.vadd(start_ix, S.vdup(T.int32(8), "int32"))
                                first4 = S.pset(32, "PAT_VL32")
                                high_sum = S.vsel(S.vselr(top, start_ix), S.vselr(lo_rows, start_ix), first4)
                                low_sum = S.vsel(S.vselr(top, low_ix), S.vselr(lo_rows, low_ix), first4)
                                agg = S.vadd(high_sum, low_sum)
                                idx_row = S.vshrs(lanes, 3)
                                sq = S.vselr(S.vld(ss[0]), idx_row)
                                one = S.vdup(T.float32(1), "float32")
                                zero = S.vdup(T.float32(0), "float32")
                                pre_bias = S.vdup(T.float32(hc_eps), "float32")
                                post_scale = S.vdup(T.float32(post_mult), "float32")
                                pre = S.vld(sc[0], "BRC_B32")
                                post_factor = S.vld(sc[1], "BRC_B32")
                                eps = S.vselr(S.vsel(pre_bias, zero, pre_mask), col8)
                                mag = S.vselr(S.vsel(one, post_scale, pre_mask), col8)
                                factor = S.vselr(S.vsel(pre, post_factor, pre_mask), col8)
                                offset = S.vselr(S.vld(bs[0]), col8)
                                square_mean = S.vmuls(sq, T.float32(1 / (4 * H)))
                                var = S.vadds(square_mean, T.float32(rms_eps))
                                inv = S.vdiv(one, S.vsqrt(var), precision="ftz_true")
                                normed = S.vmul(agg, inv)
                                logits = S.vadd(S.vmul(normed, factor), offset)
                                exponential = S.vexp(S.vmuls(logits, T.float32(-1)))
                                sig = S.vdiv(one, S.vadd(one, exponential), precision="ftz_true")
                                gates_all = S.vadd(S.vmul(mag, sig), eps)
                                S.vsts(gates[0, 0], S.vselr(gates_all, order))
                            T.ascend_set_flag("V_MTE3", 2)
                            T.ascend_wait_flag("V_MTE3", 2)
                            T.copy(gates[:8, :4], nxt[row : row + 8, :])
                            # Post tiles L-2 and L-1 remain in ru until the next
                            # wave's coefficients release Cube. Begin the next RMS
                            # sum in the spare slot without a transfer from GM.
                            pre_apply(ru, gates, li, sums, 8, 0, 2, (wave * L) % 32, False)
                        T.ascend_set_flag("MTE3_MTE2", 5)
                        T.ascend_wait_flag("MTE3_MTE2", 5)
                        T.ascend_set_flag("MTE3_V", 6)
                        T.ascend_wait_flag("MTE3_V", 6)
    else:

        @T.prim_func
        def main(
            x: T.Tensor((M, H), "bfloat16"),
            res: T.Tensor((4 * M, H), "bfloat16"),
            post: T.Tensor((M, 4), "float32"),
            comb: T.Tensor((M, 16), "float32"),
            hi: T.StridedTensor(wshape, wstride, "bfloat16"),
            lo: T.StridedTensor(wshape, wstride, "bfloat16"),
            scale: T.Tensor((2,), "float32"),
            bias: T.Tensor((8,), "float32"),
            gamma: T.Tensor((H,), gamma_type),
            w1: T.Tensor(w1_shape, "float32"),
            w2: T.Tensor((G, P, 2, 16), "float32"),
            y: T.Tensor((M, H), "bfloat16"),
            mid: T.Tensor((M * 4, H), "bfloat16"),
            nxt: T.Tensor((M, 4), "float32"),
            y_bytes: T.Tensor((M, H), "uint8"),
            y_sf: T.Tensor((M, H // 64), "int16"),
            fn_raw: T.Tensor((32 * H,), "float32"),
        ):
            with T.Kernel(G * P) as block:
                # Consecutive Cube blocks consume the same projection slice.
                group = block % G if preload else block // P
                split = block // G if preload else block % P
                start = (split * base + T.min(split, rem)) * K
                tiles = base + T.if_then_else(split < rem, 1, 0)
                coeff = T.alloc_l1((2 * sub_rows, 96), "bfloat16")
                values = T.alloc_l1((3 if retain_tiles else 2, 80, K), "bfloat16")
                a1 = T.alloc_l1((2, 16, 4 * K), "bfloat16")
                wh = T.alloc_l1((weight_slots, 4, 16, K), "bfloat16")
                wl = T.alloc_l1((2, 4, 16, K), "bfloat16")
                a0 = T.alloc_l0a((2, 16, mad_k), "bfloat16")
                bh = T.alloc_l0b((2, 16, mad_k), "bfloat16")
                bl = T.alloc_l0b((2, 16, mad_k), "bfloat16")
                acc = T.alloc_l0c((16, 16), "float32")
                raw = T.alloc_shared((16, 16 if pair_projection else 8), "float32")
                ru = T.alloc_shared((R, rows, K), "bfloat16")
                nz = T.alloc_shared((2, 9, 4 * K), "bfloat16")
                T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
                pm = T.alloc_shared((16 if cube_decode else 8, 4), "float32")
                cm = T.alloc_shared((8, 16), "float32")
                sc = T.alloc_shared((8,), "float32")
                bs = T.alloc_shared((64,), "float32")
                gw = T.alloc_shared((L * K,), gamma_type)
                ss = T.alloc_shared((64,), "float32")
                partial = T.alloc_shared((8, 16), "float32")
                first = T.alloc_shared((1, (P + 1) * 8, 16) if compact_w1 else (P + 1, 8, 16), "float32")
                gates = T.alloc_shared((8, 8), "float32")
                sums = T.alloc_shared((64,), "float32")
                second = T.alloc_shared(((P + 4) // 2, 2, 16) if linear_w2 else (P + 4, 16), "float32")
                li = T.alloc_shared(li_shape, "bfloat16")
                # For long Decode the phase-1 x pair is dead at the first
                # inter-core barrier. Reuse its space for the layer input.
                if cube_decode or cce_decode:
                    xu = T.view(li, (L, A if dense_q else 8, K))
                else:
                    xu = T.alloc_shared((2, 8, K), "bfloat16")

                qbuf = T.alloc_shared(q_shape, "uint8")
                sfbuf = T.alloc_shared((8, 128), "int16")

                hi_tiles = T.view(wh, (weight_slots, 16, 4 * K))
                lo_tiles = T.view(wl, (2, 16, 4 * K))
                with T.Cube():
                    if fuse_split and not hide_split:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 3)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 19)
                    if cube_decode:
                        cube_post_and_project(
                            x, res, hi, lo, 0, group * B, coeff, values, a1, wh, hi_tiles, a0, bh, acc, ru, start
                        )
                    else:
                        # The paired schedule uses columns 8..15 for the low plane.
                        T.ascend_set_flag("M_MTE1", 0)
                        T.ascend_set_flag("M_MTE1", 1)
                        load_weights(hi, lo, wh, wl, 0, start)
                        for h in T.serial(tiles):
                            s = h % 2
                            if h + 1 < tiles:
                                if h >= 1:
                                    T.ascend_wait_flag("MTE1_MTE2", 5 - s)
                                load_weights(hi, lo, wh, wl, 1 - s, start + (h + 1) * K)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 4 + s)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 20 + s)
                            T.ascend_wait_flag("MTE2_MTE1", 4 + s)
                            for k in T.unroll(k_steps, explicit=True):
                                kb = s if wide_96 else k % 2
                                T.ascend_wait_flag("M_MTE1", kb)
                                T.copy(a1[s, :, k * mad_k : (k + 1) * mad_k], a0[kb, :, :])
                                T.copy(hi_tiles[s, :, k * mad_k : (k + 1) * mad_k], bh[kb, :, :])
                                if not pair_projection:
                                    T.copy(lo_tiles[s, :, k * mad_k : (k + 1) * mad_k], bl[kb, :, :])
                                T.ascend_set_flag("MTE1_M", kb)
                                T.ascend_wait_flag("MTE1_M", kb)
                                T.gemm(
                                    a0[kb, :, :],
                                    bh[kb, :, :],
                                    acc,
                                    transpose_B=True,
                                    clear_accum=(h * k_steps + k == 0),
                                )
                                if not pair_projection:
                                    T.gemm(a0[kb, :, :], bl[kb, :, :], acc, transpose_B=True, clear_accum=False)
                                T.ascend_set_flag("M_MTE1", kb)
                            if h + 2 < tiles:
                                T.ascend_set_flag("MTE1_MTE2", 4 + s)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 6 + s)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 22 + s)
                    T.ascend_wait_flag("M_MTE1", 0)
                    T.ascend_wait_flag("M_MTE1", 1)
                    T.ascend_set_flag("M_FIX", 0)
                    T.ascend_wait_flag("M_FIX", 0)
                    if pair_projection:
                        T.dual_copy(acc, raw[:8, :])
                    else:
                        T.dual_copy(acc[:, :8], raw[:8, :])
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 24)

                with T.Vector() as sid:
                    row = group * B + sid * A
                    n = A if cube_decode or cce_decode else T.max(0, T.min(A, M - row))
                    if fuse_split:
                        # Each of 64 AIVs owns one contiguous segment of the FP32
                        # weights. Both planes are complete before any Cube reads.
                        pos = (block * 2 + sid) * part
                        src = T.alloc_shared((part,), "float32")
                        high_ub = T.alloc_shared((part,), "bfloat16")
                        low_ub = T.alloc_shared((part,), "bfloat16")
                        T.copy(fn_raw[pos : pos + part], src, l2_cache_ctrl="normal_lv")
                        T.ascend_set_flag("MTE2_V", 7)
                        if hide_split:
                            # These transfers are independent of the FP32 weight
                            # conversion. Wait for them only when building Post.
                            T.copy(post[row : row + n, :], pm[:n, :], l2_cache_ctrl="normal_lv")
                            T.copy(comb[row : row + n, :], cm[:n, :], l2_cache_ctrl="normal_lv")
                            T.ascend_set_flag("MTE2_V", 5)
                            load_inputs(x, res, xu, ru, row, n, start, 0, 0)
                        T.ascend_wait_flag("MTE2_V", 7)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            for j in T.serial(part // 64):
                                weight = S.vld(src[j * 64])
                                high = S.vcvt(weight, "bfloat16", m32)
                                hi32 = S.vcvt(high, "float32", m16)
                                low = S.vcvt(S.vsub(weight, hi32), "bfloat16", m32)
                                S.vsts(high_ub[j * 64], high, m32, "PK_B32")
                                S.vsts(low_ub[j * 64], low, m32, "PK_B32")
                        T.ascend_set_flag("V_MTE3", 7)
                        T.ascend_wait_flag("V_MTE3", 7)
                        T.copy(
                            high_ub, hi[block % 4, block // 4, sid * part : (sid + 1) * part], l2_cache_ctrl="normal_lv"
                        )
                        T.copy(
                            low_ub, lo[block % 4, block // 4, sid * part : (sid + 1) * part], l2_cache_ctrl="normal_lv"
                        )
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 2)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 2)
                        T.ascend_set_flag("MTE2_MTE3", 7)
                        T.ascend_wait_flag("MTE2_MTE3", 7)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3 + sid * 16)
                    if n > 0:
                        if not hide_split:
                            T.copy(post[row : row + n, :], pm[:n, :], l2_cache_ctrl="normal_lv")
                            T.copy(comb[row : row + n, :], cm[:n, :], l2_cache_ctrl="normal_lv")
                        if cube_decode:
                            if hide_split:
                                T.ascend_wait_flag("MTE2_V", 5)
                            else:
                                T.ascend_set_flag("MTE2_V", 0)
                                T.ascend_wait_flag("MTE2_V", 0)
                                load_inputs(x, res, xu, ru, row, n, start, 0, 0)
                            make_coeff(pm, cm, coeff, sid)
                            if resident_presplit_q:
                                # Queue tile 2 before starting tile 0. The two tiles
                                # have distinct slots and independent MTE2_V events.
                                load_inputs(x, res, xu, ru, row, n, start + 2 * K, 1, 2)
                            elif preload:
                                # All four Vector input slices have distinct UB
                                # slots. PreApply takes over li after the barrier.
                                for ix in T.unroll(1, 4, explicit=True):
                                    load_inputs(x, res, xu, ru, row, n, start + 2 * ix * K, ix, 2 * ix)
                        else:
                            load_inputs(x, res, xu, ru, row, n, start, 0, 0)
                        T.copy(scale, sc[:2], l2_cache_ctrl="normal_lv")
                        T.copy(bias, bs[:8], l2_cache_ctrl="normal_lv")
                        T.copy(gamma[start : start + tiles * K], gw[: tiles * K], l2_cache_ctrl="normal_lv")
                        T.ascend_set_flag("MTE2_V", 6)
                    # A 16-row projection consumes eight NZ rows from each
                    # AIV, including the zero tail of a partial group.
                    if not cube_decode or short_post:
                        if n < 8:
                            with T.SimdVF():
                                zero = S.vdup(T.bfloat16(0), "bfloat16")
                                for t in T.serial(n, 8):
                                    for j in T.serial(4 * K // 128):
                                        S.vsstb(zero, nz[0, t, j * 128], T.int32(9 << 16))
                                        S.vsstb(zero, nz[1, t, j * 128], T.int32(9 << 16))
                    if cube_decode:
                        for h in T.serial(L - 1 if peel_last_post else L):
                            s = h % 2
                            if h >= 2:
                                T.ascend_wait_flag("MTE3_V", s + 2)
                            inp = (h // 2) % 2
                            if s == 0:
                                if not preload and h + 2 < L:
                                    if h >= 2:
                                        T.ascend_wait_flag("MTE3_MTE2", 2)
                                    load_inputs(x, res, xu, ru, row, n, start + (h + 2) * K, 1 - inp, (h + 2) % R)
                                slot = h // 2 if preload else inp
                                T.ascend_wait_flag("MTE2_V", slot)
                                post_pack(xu, ru, pm, cm, nz, ss, slot, h % R, n, h)
                            else:
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", inp + 16 * sid)
                                with T.SimdVF():
                                    f = S.pset(32)
                                    b = S.pset(16)
                                    for t in T.serial(A):
                                        sq = S.alloc_var("float32")
                                        sq = S.vdup(T.float32(0), "float32")
                                        for i in T.serial(8):
                                            vals = S.vld(ru[h % R, t * 4 + i // 2, (i % 2) * 128])
                                            S.vsstb(vals, nz[s, t, i * 128], T.int32(9 << 16), b)
                                            even = S.vcvt(vals, "float32", b, part=0)
                                            odd = S.vcvt(vals, "float32", b, part=1)
                                            S.vmula(sq, even, even)
                                            S.vmula(sq, odd, odd)
                                        reduced = S.alloc_var("float32")
                                        reduced = S.vcadd(sq)
                                        if h != 0:
                                            reduced = S.vadd(reduced, S.vld(ss[t], "BRC_B32"))
                                        S.vsts(ss[t], reduced, f, "ONEPT_B32")
                            T.ascend_set_flag("V_MTE3", s)
                            T.ascend_wait_flag("V_MTE3", s)
                            if h >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 + s + sid * 16)
                            T.dual_copy(nz[s, :8, :], a1[s, :, :])
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + s + 16 * sid)
                            if resident_presplit_q and h == 0:
                                # Slots 2 and 3 stay resident until the end of Post.
                                for ix in T.unroll(2, 4, explicit=True):
                                    load_inputs(x, res, xu, ru, row, n, start + 2 * ix * K, ix, 2 * ix)
                            if h + 2 < L:
                                T.ascend_set_flag("MTE3_V", s + 2)
                            col = start + h * K
                            if not resident:
                                # A streaming tile can be overwritten by Fixpipe
                                # only after the residual store has consumed it.
                                T.copy(
                                    ru[h % R, :, :],
                                    mid[row * 4 : (row + 8) * 4, col : col + K],
                                    l2_cache_ctrl="normal_lv",
                                )
                                if s == 1 and h + 4 < L:
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2 + inp + sid * 16)
                            elif h + 1 < L:
                                T.copy(
                                    ru[h, : A * 4, :], mid[row * 4 : (row + A) * 4, col : col + K], l2_cache_ctrl=STORE_OUTPUT
                                )
                            if not preload and s == 0 and h + 4 < L:
                                T.ascend_set_flag("MTE3_MTE2", 2)
                        if peel_last_post:
                            # Tile 6 has an independent UB slot and a final even NZ slot.
                            T.ascend_wait_flag("MTE3_V", 2)
                            T.ascend_wait_flag("MTE2_V", 3)
                            post_pack(xu, ru, pm, cm, nz, ss, 3, L - 1, n, L - 1, deliver_before_square)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 + sid * 16)
                            T.dual_copy(nz[0, :8, :], a1[0, :, :])
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + 16 * sid)
                            if deliver_before_square:
                                # Re-read the rounded BF16 values while MTE3 sends NZ to L1.
                                # Keep the exact original half, route, even, odd reduction.
                                with T.SimdVF():
                                    f6 = S.pset(32)
                                    b6 = S.pset(16)
                                    for t in T.serial(A):
                                        sq6 = S.alloc_var("float32")
                                        sq6 = S.vdup(T.float32(0), "float32")
                                        for half in T.unroll(K // 128, explicit=True):
                                            for j in T.serial(4):
                                                y6 = S.vld(ru[L - 1, t * 4 + j, half * 128])
                                                e6 = S.vcvt(y6, "float32", b6, part=0)
                                                o6 = S.vcvt(y6, "float32", b6, part=1)
                                                S.vmula(sq6, e6, e6)
                                                S.vmula(sq6, o6, o6)
                                        reduced6 = S.vcadd(sq6)
                                        total6 = S.vadd(reduced6, S.vld(ss[t], "BRC_B32"))
                                        S.vsts(ss[t], total6, f6, "ONEPT_B32")
                    else:
                        # Phase 1. Keep all residual tiles for short T, use a ring for long T.
                        for h in T.serial(tiles):
                            s = h % 2
                            rb = h % R if keep_four else (h if resident else s)
                            if n > 0:
                                if h + 1 < tiles:
                                    if h >= 1:
                                        if resident:
                                            T.ascend_wait_flag("V_MTE2", 1 - s)
                                        else:
                                            T.ascend_wait_flag("MTE3_MTE2", 1 - s)
                                    nr = (h + 1) % R if keep_four else (h + 1 if resident else 1 - s)
                                    load_inputs(x, res, xu, ru, row, n, start + (h + 1) * K, 1 - s, nr)
                                T.ascend_wait_flag("MTE2_V", s)
                            if h >= 2:
                                T.ascend_wait_flag("MTE3_V", s + 2)
                            post_pack(xu, ru, pm, cm, nz, ss, s, rb, n, h)
                            if resident and n > 0 and h + 2 < tiles:
                                T.ascend_set_flag("V_MTE2", s)
                            T.ascend_set_flag("V_MTE3", s)
                            T.ascend_wait_flag("V_MTE3", s)
                            if h >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 + s + sid * 16)
                            T.dual_copy(nz[s, :8, :], a1[s, :, :])
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + s + sid * 16)
                            if h + 2 < tiles:
                                T.ascend_set_flag("MTE3_V", s + 2)
                            if n > 0:
                                col = start + h * K
                                if resident:
                                    if packed_rows or h + 1 < tiles:
                                        T.copy(
                                            ru[rb, : n * 4, :],
                                            mid[row * 4 : (row + n) * 4, col : col + K],
                                            l2_cache_ctrl=STORE_OUTPUT,
                                        )
                                else:
                                    T.copy(
                                        ru[rb, : n * 4, :],
                                        mid[row * 4 : (row + n) * 4, col : col + K],
                                        l2_cache_ctrl="normal_lv",
                                    )
                                    if h + 2 < tiles:
                                        T.ascend_set_flag("MTE3_MTE2", s)

                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 8 + sid * 16)
                    if P > 1:
                        if n > 0:
                            with T.SimdVF():
                                zero_sum = S.vdup(T.float32(0), "float32")
                                S.vsts(sums[0], zero_sum)
                                if compact_w1:
                                    ii = S.vci(0, "int32")
                                    ycol = S.vand(ii, S.vdup(T.int32(7), "int32"))
                                    yrow = S.vand(ii, S.vdup(T.int32(24), "int32"))
                                    yidx = S.vadd(S.vadd(yrow, yrow), ycol)
                                    top_sum = S.vadd(S.vld(raw[0, 0]), S.vld(raw[0, 8]))
                                    top_v = S.vselr(top_sum, yidx)
                                    if A > 4:
                                        bot_sum = S.vadd(S.vld(raw[4, 0]), S.vld(raw[4, 8]))
                                        first_half_w = S.pset(32, "PAT_VL32")
                                        packed_proj = S.vsel(top_v, S.vselr(bot_sum, yidx), first_half_w)
                                    else:
                                        packed_proj = top_v
                                    if A == 8:
                                        S.vsts(partial[0, 0], packed_proj)
                                        sum8 = S.pset(32, "PAT_VL8")
                                        lane16 = S.pset(32, "PAT_VL16")
                                        S.vsts(partial[4, 0], S.vsel(S.vld(ss[0]), zero_sum, sum8), lane16)
                                    else:
                                        # k=48..53 (or 32..35) refers to consecutive per-row sums.
                                        logits_mask = S.update_mask(T.int32(A * 8))
                                        sum_idx = S.vand(ii, S.vdup(T.int32(7), "int32"))
                                        sums_v = S.vselr(S.vld(ss[0]), sum_idx)
                                        S.vsts(partial[0, 0], S.vsel(packed_proj, sums_v, logits_mask))
                                else:
                                    lanes = S.pset(32, "PAT_VL16")
                                    first_nine = S.update_mask(T.int32(9))
                                    for t in T.serial(n):
                                        if pair_projection:
                                            projected = S.vadd(S.vld(raw[t, 0]), S.vld(raw[t, 8]))
                                        else:
                                            projected = S.vld(raw[t, 0])
                                        first8 = S.pset(32, "PAT_VL8")
                                        square = S.vld(ss[t], "BRC_B32")
                                        mixed = S.vsel(projected, square, first8)
                                        finished = S.vsel(mixed, zero_sum, first_nine)
                                        S.vsts(partial[t, 0], finished, lanes)
                            T.ascend_set_flag("V_MTE3", 1)
                            T.ascend_wait_flag("V_MTE3", 1)
                            if compact_w1:
                                T.copy(partial[:w1_rows, :], w1[group, sid, split * w1_rows : (split + 1) * w1_rows, :], l2_cache_ctrl="normal_lv")
                            else:
                                T.copy(partial[:n, :], w1[group, split, sid, :n, :], l2_cache_ctrl="normal_lv")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 0)

                    elif not resident:
                        if n > 0:
                            # Drain residual_mid before the same AIV fetches it back.
                            T.ascend_set_flag("MTE3_MTE2", 3)
                            T.ascend_wait_flag("MTE3_MTE2", 3)

                    # Phase 2. Each H split independently reconstructs the same eight gates.
                    if n > 0:
                        if P > 1:
                            if compact_w1:
                                T.copy(w1[group, sid, : P * w1_rows, :], first[0, : P * w1_rows, :], l2_cache_ctrl="normal_lv")
                            else:
                                T.copy(w1[group, :, sid, :n, :], first[:P, :n, :], l2_cache_ctrl="notalloc_keep")
                            T.ascend_set_flag("MTE2_V", 2)
                        if paired_pre:
                            pairs = T.view(ru, (3, 32, 2 * K))
                            T.copy(
                                mid[row * 4 : (row + n) * 4, start : start + 2 * K],
                                pairs[1, :, :],
                                l2_cache_ctrl="notalloc_keep",
                            )
                            T.ascend_set_flag("MTE2_V", 0)
                        elif not resident:
                            T.copy(
                                mid[row * 4 : (row + n) * 4, start : start + K],
                                ru[read_base, : n * 4, :],
                                l2_cache_ctrl="notalloc_keep",
                            )
                            T.ascend_set_flag("MTE2_V", 0)
                        if P > 1:
                            T.ascend_wait_flag("MTE2_V", 2)
                        T.ascend_wait_flag("MTE2_V", 6)
                        if vector_gates:
                            # One or two 64-lane loads per H slice contain up to eight rows
                            # of [8 logits, sumsq, padding]. Compact before exp/div.
                            with T.SimdVF():
                                first_half = S.pset(32, "PAT_VL32")
                                pre_mask = S.pset(32, "PAT_VL4")
                                lanes = S.vci(0, "int32")
                                col8 = S.vand(lanes, S.vdup(T.int32(7), "int32"))
                                row8 = S.vand(lanes, S.vdup(T.int32(24), "int32"))
                                row16 = S.vadd(row8, row8)
                                # Slot 4 (the first post gate) goes to the start of
                                # each row so post_next DMA has an aligned UB base.
                                order = S.vxor(lanes, S.vdup(T.int32(4), "int32"))
                                pos = S.vadd(row16, col8)
                                sq_pos = S.vadd(row16, S.vdup(T.int32(8), "int32"))
                                if compact_w1:
                                    merged = S.alloc_var("float32")
                                    merged = S.vld(first[0, 0, 0])
                                    if A == 8:
                                        tail_sums = S.alloc_var("float32")
                                        tail_sums = S.vld(first[0, 4, 0])
                                    for z in T.unroll(1, P, explicit=True):
                                        merged = S.vadd(merged, S.vld(first[0, z * w1_rows, 0]))
                                        if A == 8:
                                            tail_sums = S.vadd(tail_sums, S.vld(first[0, z * w1_rows + 4, 0]))
                                    agg = merged
                                    idx_row = S.vshrs(lanes, 3)
                                    if A == 8:
                                        sq = S.vselr(tail_sums, idx_row)
                                    else:
                                        sq = S.vselr(merged, S.vadd(idx_row, S.vdup(T.int32(A * 8), "int32")))
                                else:
                                    top = S.alloc_var("float32")
                                    bottom = S.alloc_var("float32")
                                    top = S.vld(first[0, 0, 0])
                                    if A > 4:
                                        bottom = S.vld(first[0, 4, 0])
                                    for z in T.serial(1, P):
                                        top = S.vadd(top, S.vld(first[z, 0, 0]))
                                        if A > 4:
                                            bottom = S.vadd(bottom, S.vld(first[z, 4, 0]))
                                    if A <= 4:
                                        agg = S.vselr(top, pos)
                                        sq = S.vselr(top, sq_pos)
                                    else:
                                        agg = S.vsel(S.vselr(top, pos), S.vselr(bottom, pos), first_half)
                                        sq = S.vsel(S.vselr(top, sq_pos), S.vselr(bottom, sq_pos), first_half)
                                one = S.vdup(T.float32(1), "float32")
                                zero = S.vdup(T.float32(0), "float32")
                                pre_bias = S.vdup(T.float32(hc_eps), "float32")
                                post_scale = S.vdup(T.float32(post_mult), "float32")
                                pre = S.vld(sc[0], "BRC_B32")
                                post_factor = S.vld(sc[1], "BRC_B32")
                                eps = S.vselr(S.vsel(pre_bias, zero, pre_mask), col8)
                                mag = S.vselr(S.vsel(one, post_scale, pre_mask), col8)
                                factor = S.vselr(S.vsel(pre, post_factor, pre_mask), col8)
                                offset = S.vselr(S.vld(bs[0]), col8)
                                square_mean = S.vmuls(sq, T.float32(1 / (4 * H)))
                                var = S.vadds(square_mean, T.float32(rms_eps))
                                inv = S.vdiv(one, S.vsqrt(var), precision="ftz_true")
                                normed = S.vmul(agg, inv)
                                logits = S.vadd(S.vmul(normed, factor), offset)
                                exponential = S.vexp(S.vmuls(logits, T.float32(-1)))
                                sig = S.vdiv(one, S.vadd(one, exponential), precision="ftz_true")
                                gates_all = S.vadd(S.vmul(mag, sig), eps)
                                S.vsts(gates[0, 0], S.vselr(gates_all, order))
                        else:
                            with T.SimdVF():
                                four = S.pset(32, "PAT_VL4")
                                eight = S.pset(32, "PAT_VL8")
                                one = S.vdup(T.float32(1), "float32")
                                zero = S.vdup(T.float32(0), "float32")
                                pre_bias = S.vdup(T.float32(hc_eps), "float32")
                                eps = S.vsel(pre_bias, zero, four)
                                post_scale = S.vdup(T.float32(post_mult), "float32")
                                mag = S.vsel(one, post_scale, four)
                                scale_pre = S.vld(sc[0], "BRC_B32")
                                scale_post = S.vld(sc[1], "BRC_B32")
                                factor = S.vsel(scale_pre, scale_post, four)
                                offset = S.vld(bs[0])
                                # UB -> GM must start on a 32-byte boundary. Put post in
                                # lanes 0..3 for DMA, and read pre from lanes 4..7 in VF.
                                order = S.vand(S.vci(4, "int32"), S.vdup(T.int32(7), "int32"), eight)
                                idx = S.vdup(T.int32(8), "int32")
                                for t in T.serial(n):
                                    agg = S.alloc_var("float32")
                                    sq = S.alloc_var("float32")
                                    if P > 1:
                                        agg = S.vdup(T.float32(0), "float32")
                                        for z in T.serial(P):
                                            partial_values = S.vld(first[z, t, 0])
                                            active16 = S.pset(32, "PAT_VL16")
                                            agg = S.vadd(agg, partial_values, active16)
                                        sq = S.vselr(agg, idx)
                                    else:
                                        agg = S.vld(raw[t, 0])
                                        sq = S.vld(ss[t], "BRC_B32")
                                    square_mean = S.vmuls(sq, T.float32(1 / (4 * H)))
                                    var = S.vadds(square_mean, T.float32(rms_eps))
                                    rms = S.vsqrt(var)
                                    inv = S.vdiv(one, rms, precision="ftz_true")
                                    normed = S.vmul(agg, inv)
                                    scaled = S.vmul(normed, factor)
                                    logits = S.vadd(scaled, offset, eight)
                                    negative = S.vmuls(logits, T.float32(-1))
                                    exponential = S.vexp(negative)
                                    denominator = S.vadd(one, exponential)
                                    sig = S.vdiv(one, denominator, eight, precision="ftz_true")
                                    scaled_gates = S.vmul(mag, sig)
                                    gate_values = S.vadd(scaled_gates, eps)
                                    ordered = S.vselr(gate_values, order)
                                    S.vsts(gates[t, 0], ordered, eight)
                        if not cube_decode and split == 0:
                            T.ascend_set_flag("V_MTE3", 2)
                            T.ascend_wait_flag("V_MTE3", 2)
                            T.copy(gates[:n, :4], nxt[row : row + n, :])
                        if packed_rows:
                            # The first inter-core barrier completes every residual store.
                            # Reuse route 0 only after the four input routes are in registers.
                            pre_apply(ru, gates, ru, sums, n, 0, tiles)
                        elif paired_pre:
                            # After W1, the 36 KiB NZ staging area is dead. Its
                            # first 32 KiB hold one 512-column contiguous reread.
                            # The other reread uses ru[2:4]. Keep tiles 10,11
                            # in ru[4:6] and tiles 12,13 in ru[0:2].
                            recycled = T.view(nz, (1, 36, 2 * K))
                            for pair in T.serial(5):
                                s = pair % 2
                                if pair < 4:
                                    if pair > 0:
                                        T.ascend_wait_flag("V_MTE2", 1 - s)
                                    col = start + (pair + 1) * 2 * K
                                    if s == 0:
                                        T.copy(mid[row * 4 : (row + n) * 4, col : col + 2 * K],
                                               recycled[0, :32, :], l2_cache_ctrl="notalloc_keep")
                                    else:
                                        T.copy(mid[row * 4 : (row + n) * 4, col : col + 2 * K],
                                               pairs[1, :, :], l2_cache_ctrl="notalloc_keep")
                                    T.ascend_set_flag("MTE2_V", 1 - s)
                                T.ascend_wait_flag("MTE2_V", s)
                                if s == 0:
                                    pre_apply(pairs, gates, li, sums, n, pair * 2, 2, 1, True)
                                else:
                                    pre_apply(recycled, gates, li, sums, n, pair * 2, 2, 0, True)
                                if pair < 3:
                                    T.ascend_set_flag("V_MTE2", s)
                            pre_apply(ru, gates, li, sums, n, 10, 2, 4)
                            pre_apply(ru, gates, li, sums, n, 12, 2)
                        elif resident:
                            # One VF and one horizontal reduction per token across all H tiles.
                            pre_apply(ru, gates, li, sums, n, 0, tiles)
                        else:
                            reread = L - 4 if keep_four else tiles
                            for h in T.serial(reread):
                                s = h % 2
                                if h + 1 < reread:
                                    if h >= 1:
                                        T.ascend_wait_flag("V_MTE2", 1 - s)
                                    col = start + (h + 1) * K
                                    T.copy(
                                        mid[row * 4 : (row + n) * 4, col : col + K],
                                        ru[read_base + 1 - s, : n * 4, :],
                                        l2_cache_ctrl="notalloc_keep",
                                    )
                                    T.ascend_set_flag("MTE2_V", 1 - s)
                                T.ascend_wait_flag("MTE2_V", s)
                                pre_apply(ru, gates, li, sums, n, h, 1, read_base + s)
                                if h + 2 < reread:
                                    T.ascend_set_flag("V_MTE2", s)
                            if keep_four:
                                # Preserve the CCE order and one reduction per tile.
                                for h in T.serial(L - 4, L):
                                    pre_apply(ru, gates, li, sums, n, h, 1, h % R)
                        if P > 1:
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            if linear_w2:
                                # Group four 64-byte sums by Vector lane; retain the workspace ABI.
                                T.copy(sums[:16], w2[group, sid * (P // 2) + split // 2, split % 2, :], l2_cache_ctrl="normal_lv")
                            else:
                                T.copy(sums[:16], w2[group, split, sid, :], l2_cache_ctrl="normal_lv")
                    if P > 1:
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                        # Only W2 is shared. Gate output is independent of
                        # the RMS reduction and the V_MTE3 fence has fired.
                        if cube_decode and split == 0:
                            T.copy(gates[:n, :4], nxt[row : row + n, :])
                        T.ascend_sync_inter_wait("PIPE_MTE2", 1)

                    # Phase 3. The layer input stays in UB while we reduce its sum of squares.
                    if n > 0:
                        if P > 1:
                            if linear_w2:
                                T.copy(w2[group, sid * (P // 2) : (sid + 1) * (P // 2), :, :], second[: P // 2, :, :], l2_cache_ctrl="notalloc_keep")
                            else:
                                T.copy(w2[group, :, sid, :], second[:P, :], l2_cache_ctrl="notalloc_keep")
                            T.ascend_set_flag("MTE2_V", 5)
                        if resident and not packed_rows:
                            last = start + (tiles - 1) * K
                            T.copy(
                                ru[tiles - 1, : n * 4, :],
                                mid[row * 4 : (row + n) * 4, last : last + K],
                                l2_cache_ctrl=STORE_OUTPUT,
                            )
                        if P > 1:
                            T.ascend_wait_flag("MTE2_V", 5)
                        with T.SimdVF():
                            total = S.alloc_var("float32")
                            if P > 1:
                                total = S.vdup(T.float32(0), "float32")
                                for z in T.serial(P):
                                    if linear_w2:
                                        partial_sums = S.vld(second[z // 2, z % 2, 0])
                                    else:
                                        partial_sums = S.vld(second[z, 0])
                                    first16 = S.pset(32, "PAT_VL16")
                                    total = S.vadd(total, partial_sums, first16)
                            else:
                                local_sum = S.vld(sums[0])
                                rows_mask = S.pset(32, "PAT_VL8")
                                total = S.vsel(local_sum, S.vdup(T.float32(0), "float32"), rows_mask)
                            mean = S.vmuls(total, T.float32(1 / H))
                            one_rms = S.vdup(T.float32(1), "float32")
                            norm_square = S.vadds(mean, T.float32(norm_eps))
                            norm_rms = S.vsqrt(norm_square)
                            inv = S.vdiv(one_rms, norm_rms, precision="ftz_true")
                            if dense_y:
                                if early_y:
                                    S.vsts(sums[0], inv)
                                normalize_columns(li, gw, inv, n, 0, y_head)
                            elif dense_q:
                                if early_q:
                                    S.vsts(sums[0], inv)
                                for h in T.serial(q_head):
                                    normalize_tile(li, gw, sums, qbuf, sfbuf, h, A, 0, inv)
                            else:
                                S.vsts(sums[0], inv)
                        if dense_q:
                            output = T.view(li, (A, L * K))
                            out_q = T.view(qbuf, (A, L * K))
                            if early_q:
                                # The second VF only updates disjoint columns. Write the
                                # packed scale row once, after both VFs have completed.
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(
                                    output[:, :q_offset],
                                    y[row : row + A, start : start + q_offset],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )
                                T.copy(
                                    out_q[:, :q_offset],
                                    y_bytes[row : row + A, start : start + q_offset],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )
                                with T.SimdVF():
                                    tail_inv = S.vld(sums[0])
                                    for h in T.serial(q_head, L):
                                        normalize_tile(li, gw, sums, qbuf, sfbuf, h, A, 0, tail_inv)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            # The last VF has finished the entire scale row.
                            # Queue this short, strided store before the two
                            # larger stores on the pre-split hybrid path.
                            if resident_presplit_q:
                                T.copy(
                                    sfbuf[:A, : L * K // 64],
                                    y_sf[row : row + A, start // 64 : start // 64 + L * K // 64],
                                    l2_cache_ctrl="normal_lv",
                                )
                            T.copy(
                                output[:, q_offset:],
                                y[row : row + A, start + q_offset : start + L * K],
                                l2_cache_ctrl=STORE_OUTPUT,
                            )
                            T.copy(
                                out_q[:, q_offset:],
                                y_bytes[row : row + A, start + q_offset : start + L * K],
                                l2_cache_ctrl=STORE_OUTPUT,
                            )
                            if not resident_presplit_q:
                                T.copy(
                                    sfbuf[:A, : L * K // 64],
                                    y_sf[row : row + A, start // 64 : start // 64 + L * K // 64],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )
                        elif dense_y:
                            dense = T.view(li, (8, L * K))
                            if early_y:
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(
                                    dense[:n, : y_head * K],
                                    y[row : row + n, start : start + y_head * K],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )
                                with T.SimdVF():
                                    tail_inv = S.vld(sums[0])
                                    normalize_columns(li, gw, tail_inv, n, y_head, L)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            if early_y:
                                T.copy(
                                    dense[:n, y_head * K :],
                                    y[row : row + n, start + y_head * K : start + L * K],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )
                            else:
                                T.copy(dense[:n, :], y[row : row + n, start : start + L * K], l2_cache_ctrl=STORE_OUTPUT)
                        else:
                            for h in T.serial(tiles):
                                if quant and reuse_qslots and h >= qslots:
                                    T.ascend_wait_flag("MTE3_V", 4 + h % qslots)
                                if packed_rows:
                                    normalize(ru, gw, sums, qbuf, sfbuf, h, n)
                                else:
                                    normalize(li, gw, sums, qbuf, sfbuf, h, n)
                                T.ascend_set_flag("V_MTE3", h % 2)
                                T.ascend_wait_flag("V_MTE3", h % 2)
                                col = start + h * K
                                if packed_rows:
                                    view = T.view(ru, (R, A, 4, K))
                                    T.copy(
                                        view[h, :n, 0, :], y[row : row + n, col : col + K], l2_cache_ctrl=STORE_OUTPUT
                                    )
                                else:
                                    T.copy(li[h, :n, :], y[row : row + n, col : col + K], l2_cache_ctrl=STORE_OUTPUT)
                                if quant:
                                    T.copy(
                                        qbuf[h % qslots, :n, :],
                                        y_bytes[row : row + n, col : col + K],
                                        l2_cache_ctrl=STORE_OUTPUT,
                                    )
                                    if reuse_qslots and h + qslots < tiles:
                                        T.ascend_set_flag("MTE3_V", 4 + h % qslots)
                            if quant:
                                T.copy(
                                    sfbuf[:n, : tiles * (K // 64)],
                                    y_sf[row : row + n, start // 64 : start // 64 + tiles * (K // 64)],
                                    l2_cache_ctrl=STORE_OUTPUT,
                                )

    # Static branches leave unused arguments in the host signature. Remove
    # those buffers so the normal path needs no dummy allocations or aliases.
    unused = set()
    if not fuse_split:
        unused.add("fn_raw")
    if P == 1:
        unused.update(("w1", "w2"))
    if not quant:
        unused.update(("y_bytes", "y_sf"))
    params = [v for v in main.params if main.buffer_map[v].name not in unused]
    return tilelang.tvm.tirx.PrimFunc(
        params, main.body, main.ret_type, {v: main.buffer_map[v] for v in params}, main.attrs
    )


@lru_cache(maxsize=32)
def compile_main(plan, gamma_fp32, clamp, norm_eps, rms_eps, hc_eps, post_mult, quant=False, fuse_split=False):
    with tilelang.tvm.target.Target("ascend"):
        main = make_main(plan, gamma_fp32, clamp, norm_eps, rms_eps, hc_eps, post_mult, quant, fuse_split)
        return tilelang.compile(main, target="ascend", pass_configs=MANUAL, execution_backend=BACKEND)


@lru_cache(maxsize=8)
def compile_split(hidden, cores):
    with tilelang.tvm.target.Target("ascend"):
        return tilelang.compile(make_split(hidden, cores), target="ascend", execution_backend=BACKEND)


def presplit_ihc_fn(fn):
    """Split the first eight FP32 rows on the active NPU stream."""
    if fn.device.type != "npu" or fn.ndim != 2 or fn.shape[0] < 8 or fn.shape[1] < 512 or fn.shape[1] % 512:
        raise ValueError("expected NPU fn[>=8, 4H] with H a positive multiple of 128")
    if fn.dtype != torch.float32 or not fn.is_contiguous():
        raise ValueError("expected contiguous FP32 fn")
    with torch.npu.device(fn.device):
        cores = query(fn.device.index)["cube_cores"]
        halves = fn.new_empty((2, 8, fn.shape[1]), dtype=torch.bfloat16)
        high, low = halves.unbind(0)
        compile_split(fn.shape[1] // 4, cores)(fn[:8].view(-1), high.view(-1), low.view(-1))
        return high, low


def fused_mhc_post_ihc_pre_norm(
    x,
    residual,
    post_mix,
    comb_mix,
    fn,
    hc_scale,
    hc_base,
    norm_weight,
    norm_eps,
    rms_eps=1e-5,
    hc_eps=1e-6,
    hc_post_mult_value=2.0,
    soft_clamp_limit=None,
    fn0=None,
    fn1=None,
    y_fp8=None,
    y_sf=None,
):
    """BF16 forward. No CCE fallback. fn0/fn1 must match current fn[:8]."""
    bf, fp = torch.bfloat16, torch.float32
    device = x.device
    if device.type != "npu" or x.ndim != 2:
        raise ValueError("x must be [T,H] on an NPU")
    m, h = x.shape

    def check(name, tensor, shapes, dtypes):
        if (
            tensor.device != x.device
            or not tensor.is_contiguous()
            or tuple(tensor.shape) not in shapes
            or tensor.dtype not in dtypes
        ):
            raise ValueError(f"invalid {name} shape, dtype, device or strides")

    check("x", x, [(m, h)], [bf])
    check("residual", residual, [(m, 4, h)], [bf])
    check("post_mix", post_mix, [(m, 4), (m, 4, 1)], [fp])
    check("comb_mix", comb_mix, [(m, 4, 4)], [fp])
    check("norm_weight", norm_weight, [(h,)], [bf, fp])
    if fn.ndim != 2 or fn.shape[0] < 8 or hc_scale.ndim != 1 or hc_base.ndim != 1:
        raise ValueError("expected fn[>=8,4H], hc_scale[>=2] and hc_base[>=8]")
    check("fn", fn[:8], [(8, 4 * h)], [fp])
    check("hc_scale", hc_scale[:2], [(2,)], [fp])
    check("hc_base", hc_base[:8], [(8,)], [fp])
    if (fn0 is None) != (fn1 is None):
        raise ValueError("both split weights are required")
    if fn0 is not None:
        check("fn0", fn0, [(8, 4 * h)], [bf])
        check("fn1", fn1, [(8, 4 * h)], [bf])
    if not h or h % 128:
        raise ValueError("expected positive H divisible by 128")
    if (y_fp8 is None) != (y_sf is None):
        raise ValueError("y_fp8 and y_sf must be supplied together")
    quant = y_fp8 is not None
    if quant:
        check("y_fp8", y_fp8, [(m, h)], [torch.float8_e4m3fn])
        check("y_sf", y_sf, [(m, h // 64)], [torch.int16])
    if m == 0:
        return torch.empty_like(x), torch.empty_like(residual), x.new_empty((0, 4, 1), dtype=fp)

    if LAUNCHER == "torch":
        launch = runner(
            device.index,
            m,
            h,
            norm_weight.dtype == fp,
            soft_clamp_limit,
            float(norm_eps),
            float(rms_eps),
            float(hc_eps),
            float(hc_post_mult_value),
            quant,
            fn0 is not None,
        )
        return launch(x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight, fn0, fn1, y_fp8, y_sf)
    with torch.npu.device(x.device):
        cores = query(x.device.index)["cube_cores"]
        plan = select_plan(m, h, cores)
        kernel = compile_main(
            plan,
            norm_weight.dtype == fp,
            soft_clamp_limit,
            float(norm_eps),
            float(rms_eps),
            float(hc_eps),
            float(hc_post_mult_value),
            quant,
            plan.fuse_split and fn0 is None,
        )
        splitter = compile_split(h, cores) if fn0 is None and not plan.fuse_split else None
        return _launch(
            plan,
            kernel,
            splitter,
            x,
            residual,
            post_mix,
            comb_mix,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            fn0,
            fn1,
            y_fp8,
            y_sf,
            clamp=soft_clamp_limit,
        )


def _launch(
    plan, kernel, splitter, x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight, fn0, fn1, y_fp8, y_sf,
    *, clamp=None,
):
    import torch

    m, h = plan.tokens, plan.hidden
    bf, fp = torch.bfloat16, torch.float32
    # A single per-call allocation is stream-ordered by the Torch NPU allocator.
    # Keep partial sums and both weight halves disjoint.
    split_elems = 32 * h if fn0 is None else 0
    work = ()
    first = plan.blocks * 256 if plan.splits > 1 else 0
    total = first + first // 8
    if total or split_elems:
        scratch = x.new_empty((total + split_elems,), dtype=fp)
    if total:
        hybrid = plan.decode_schedule(DECODE_SCHEDULE, norm_weight.dtype == fp, clamp) == "hybrid"
        w1 = scratch[:first].view(_w1_shape(plan, hybrid and plan.resident and plan.max_tiles == 7))
        w2 = scratch[first:total].view(plan.groups, plan.splits, 2, 16)
        work = (w1, w2)
    fused = fn0 is None and splitter is None
    if fn0 is None:
        fn0, fn1 = scratch[total:].view(bf).chunk(2)
        if not fused:
            splitter(fn[:8].view(-1), fn0, fn1)
    hi = fn0.view(8, 4, h).transpose(0, 1)
    lo = fn1.view(8, 4, h).transpose(0, 1)
    y = torch.empty_like(x)
    mid = torch.empty_like(residual)
    nxt = x.new_empty((m, 4, 1), dtype=fp)
    extra = (y_fp8.view(torch.uint8), y_sf) if y_fp8 is not None else ()
    kernel(
        x,
        residual.view(4 * m, h),
        post_mix.view(m, 4),
        comb_mix.view(m, 16),
        hi,
        lo,
        hc_scale[:2],
        hc_base[:8],
        norm_weight,
        *work,
        y,
        mid.view(4 * m, h),
        nxt.view(m, 4),
        *extra,
        *((fn[:8].view(-1),) if fused else ()),
    )
    return y, mid, nxt
