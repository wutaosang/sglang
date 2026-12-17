"""Test the adjacent need.py on Ascend 950DT (four residual streams).

From a shell with CANN, PyTorch, torch_npu and Ascend TileLang configured:

    python3 need/need_test.py --device 1
    python3 need/need_test.py --general
    python3 need/need_test.py --perf --wait 600
    python3 need/need_test.py --model-perf --wait 600
    python3 need/need_test.py --perf --with-cce --wait 600
    python3 need/need_test.py --tails --perf --with-cce --wait 600
    python3 need/need_test.py --cpu

Default: 12 input shapes and 16 edge cases against the embedded PyTorch
Golden and per-output limits from the corrected CCE run. The 12 model calls
also check the four consumed outputs against the same limits and require
bitwise equality with the corresponding full outputs. No CCE files are
required. --cpu is a Golden-only smoke test.

--general adds dynamic token counts, other hidden widths, an empty input
and packed-weight checks. The extra precision limits are also frozen from
the corrected CCE. For H not divisible by 256, only the frozen 128-column
CCE calibration is used, even when the default CCE library is loaded.

--perf profiles the full six-output operator. --model-perf profiles the
14-argument GLM entry point and skips the pre and layer_input stores for
both implementations. Both run accuracy first, then use msprof on one idle
device to report full-call device duration and AIV MTE2 utilization.
--tails adds six calibrated wave-boundary lengths to the default cases.
Both launches of a split tail count toward the same call.
Use --with-cce for live side-by-side results. It builds a corrected copy
of ../mhc_post_pre_full under the output directory, leaving the original
untouched. Alternatively pass --cce-lib PATH for an existing corrected
library. All logs and measurements default to a fresh directory under t/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import median

import torch

SCRIPT = Path(__file__).resolve()
SOURCE = SCRIPT.with_name("need.py")


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def need_sha():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def get_op(impl):
    if impl in ("tilelang", "model"):
        if __package__:
            from . import need
        else:
            import need
        if Path(need.__file__).resolve() != SOURCE:
            raise RuntimeError("Expected the operator from the adjacent need.py")
        if impl == "model":
            ok, reason = need.mhc_post_pre_full_available()
            if not ok:
                raise RuntimeError(reason)
            return need.mhc_post_pre_full
        return need._mhc_post_pre_full_impl
    if impl != "cce":
        raise ValueError(impl)
    torch.ops.load_library(os.environ["SGLANG_GLM_MHC_FULL_SO"])
    return cce_op


def build_reference(out):
    """Fix both previous-wave H strides only in a local copy of the CCE kernel."""
    source = SCRIPT.parent.parent / "mhc_post_pre_full"
    if not source.is_dir():
        raise FileNotFoundError("Run from the mhc_pre checkout or supply --cce-lib")
    dest = out / "reference"
    shutil.copytree(source / "op_kernel", dest / "op_kernel")
    for name in ("torch_adapter.cpp", "build_standalone.sh"):
        shutil.copy2(source / name, dest / name)
    kernel = dest / "op_kernel/mhc_post_pre_full.cce"
    data = kernel.read_text()
    # With kBlockH=256 the original hard-coded 128 mixes up rows across waves.
    pattern = (
        r"vf_pre_apply_mix_tiled<128>(\(\s*ub_inter_res\[hb\],[^;]*?prev_sub_actual_m,\s*)128,"
    )
    data, count = re.subn(pattern, r"vf_pre_apply_mix_tiled<kBlockH>\g<1>kBlockH,", data)
    expected = "9a98c47d1725c160336a588af5e36e6802e8f20858080672103749de3ddecfb1"
    if count != 2 or hashlib.sha256(data.encode()).hexdigest() != expected:
        raise ValueError("Unexpected CCE source revision. Check both previous-wave calls.")
    kernel.write_text(data)
    env = os.environ.copy()
    env.pop("EXTRA_CCE_FLAGS", None)
    env.pop("EXTRA_HOST_FLAGS", None)
    env["PYTHON_BIN"] = sys.executable
    with (out / "build.log").open("w") as log:
        subprocess.run(
            ["bash", str(dest / "build_standalone.sh")],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )
    return dest / "build/libmhc_post_pre_full_cce.so"


def cce_op(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float = 2.0,
    post_soft_clamp_limit: float | None = None,
    sinkhorn_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    rmsnorm_weight: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_scale: float | None = None,
    write_layer_input: bool = True,
    write_pre: bool = True,
):
    op = torch.ops.cce.mhc_post_pre_full
    clamp = 0.0 if post_soft_clamp_limit is None else float(post_soft_clamp_limit)
    return op(
        x,
        residual,
        post_mix,
        fn,
        hc_scale,
        hc_base,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_post_mult_value),
        clamp,
        float(sinkhorn_eps),
        int(sinkhorn_iters),
        rmsnorm_weight,
        float(rmsnorm_eps),
        rmsnorm_scale,
        bool(write_layer_input),
        bool(write_pre),
    )


# Input generation and precision checks.
H, N = 7168, 4
WEIGHT_SEED = 20261216
PARAMS = {
    "rms_eps": 1e-5,
    "hc_pre_eps": 1e-6,
    "hc_post_mult_value": 2.0,
    "post_soft_clamp_limit": 50000.0,
    "sinkhorn_eps": 1e-6,
    "sinkhorn_iters": 20,
    "rmsnorm_eps": 1e-6,
    "rmsnorm_scale": 1.0,
}
OUTPUTS = ("new_residual", "pre", "post", "comb", "layer_input", "y_normed")
MODEL_OUTPUTS = ("new_residual", "post", "comb", "y_normed")


def model_inputs(data):
    """The GLM adapter fixes the norm scale to one and owns both write flags."""
    args = data.copy()
    if args.pop("rmsnorm_scale") != 1.0:
        raise ValueError("GLM calls require unit RMSNorm scale")
    return args


@dataclass(frozen=True)
class Case:
    batch: int
    seqlen: int
    hidden: int = H

    @property
    def tokens(self):
        return self.batch * self.seqlen

    @property
    def name(self):
        phase = "prefill" if self.seqlen >= 4096 else "decode"
        suffix = "" if self.hidden == H else f"_h{self.hidden}"
        return f"{phase}_b{self.batch}_s{self.seqlen}{suffix}"

    @property
    def seed(self):
        return 41000 + 65536 * self.batch + self.seqlen


CASES = (
    Case(1, 16),
    Case(1, 32),
    Case(1, 64),
    Case(1, 96),
    Case(1, 128),
    Case(64, 4),
    Case(96, 1),
    Case(128, 2),
    Case(256, 1),
    Case(1, 4096),
    Case(1, 8192),
    Case(1, 16384),
)
RELEASE_CASES = CASES
BY_NAME = {c.name: c for c in CASES}


def weights(hidden=H):
    """One synthetic FP32 projection and BF16 gamma per hidden width."""
    g = torch.Generator(device="cpu").manual_seed(WEIGHT_SEED)

    def normal(*shape):
        return torch.randn(shape, generator=g, device="cpu", dtype=torch.float32)

    return {
        "fn": normal(24, N * hidden) * 0.05,
        "hc_scale": normal(3) * 0.2,
        "hc_base": normal(24) * 0.1,
        "rmsnorm_weight": (1 + normal(hidden) * 0.1).bfloat16(),
    }


def make(case, fixed, variant="normal"):
    """Generate in [B, S, ...] order, then expose the flattened CCE ABI."""
    g = torch.Generator(device="cpu").manual_seed(case.seed)

    def sample(*tail, dtype=torch.bfloat16):
        shape = (case.batch, case.seqlen, *tail)
        return torch.randn(shape, generator=g, device="cpu", dtype=dtype).flatten(0, 1)

    x = sample(case.hidden)
    residual = sample(N, case.hidden)
    post_mix = sample(N, dtype=torch.float32).sigmoid() * 2
    if variant == "zero":
        x.zero_()
        residual.zero_()
    elif variant == "large":
        x.mul_(10000)
        residual.mul_(10000)
    elif variant == "duplicates":
        for tensor in (x, residual, post_mix):
            tensor[1::2].copy_(tensor[:-1:2])
    elif variant != "normal":
        raise ValueError(f"Unknown input variant {variant}")
    return dict(x=x, residual=residual, post_mix=post_mix, **fixed, **PARAMS)


def digest(data):
    """Hash all scalar parameters and exact tensor bytes without duplicating large inputs."""
    h = hashlib.sha256()
    for name, value in sorted(data.items()):
        h.update(name.encode())
        if torch.is_tensor(value):
            if value.device.type != "cpu" or not value.is_contiguous():
                raise ValueError(f"Hash the contiguous CPU master copy of {name}")
            h.update(str((tuple(value.shape), value.dtype)).encode())
            if value.numel():
                h.update(memoryview(value.view(torch.uint8).numpy()).cast("B"))
        else:
            h.update(str(value).encode())
    return h.hexdigest()


def move(data, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def check_shapes(case, out, norm=True):
    t, h = case.tokens, case.hidden
    shapes = ((t, N, h), (t, N), (t, N), (t, N, N), (t, h), (t, h))
    for name, x, shape in zip(OUTPUTS, out, shapes, strict=True):
        if name == "y_normed" and not norm:
            if x is not None:
                raise ValueError("Expected y_normed=None when rmsnorm_weight is absent")
            continue
        dtype = torch.float32 if name in ("pre", "post", "comb") else torch.bfloat16
        if not torch.is_tensor(x) or x.dtype != dtype or tuple(x.shape) != shape:
            raise ValueError(f"{name} must be {shape} {dtype}")


# PyTorch reference from mhc_post_pre_full/mhc_post_pre_full.py.
IHC_HC_MULT = N


def _sinkhorn(comb: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return comb


@torch.no_grad()
def golden(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float = 2.0,
    post_soft_clamp_limit: float | None = None,
    sinkhorn_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    rmsnorm_weight: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_scale: float | None = None,
):
    T, n, H = residual.shape
    assert n == IHC_HC_MULT

    p = residual.float() + post_mix.reshape(T, n, 1).float() * x.float().unsqueeze(1)
    p = p.to(torch.bfloat16)
    if post_soft_clamp_limit is not None and post_soft_clamp_limit > 0:
        lim = float(post_soft_clamp_limit)
        p = (lim * torch.tanh(p.float() / lim)).to(torch.bfloat16)
    new_residual = p

    flat = new_residual.reshape(T, n * H).float()
    inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    mixes = torch.nn.functional.linear(flat, fn[: 2 * n + n * n].float()) * inv_rms

    pre = torch.sigmoid(mixes[:, :n] * hc_scale[0] + hc_base[:n]) + hc_pre_eps
    post = hc_post_mult_value * torch.sigmoid(
        mixes[:, n : 2 * n] * hc_scale[1] + hc_base[n : 2 * n]
    )
    comb = mixes[:, 2 * n :].view(T, n, n) * hc_scale[2] + hc_base[2 * n :].view(n, n)
    # Softmax + column normalize always run; only the row/column loop is
    # skipped when sinkhorn_iters <= 0 (matching the framework).
    comb = _sinkhorn(comb, sinkhorn_eps, sinkhorn_iters)

    layer_input = (pre.unsqueeze(-1) * new_residual.float()).sum(1).to(torch.bfloat16)
    y_normed = None
    if rmsnorm_weight is not None:
        w = rmsnorm_weight.float()
        scale = 1.0 if rmsnorm_scale is None else float(rmsnorm_scale)
        y = (
            layer_input.float()
            * torch.rsqrt(layer_input.float().square().mean(-1, keepdim=True) + rmsnorm_eps)
            * w
            * scale
        ).to(torch.bfloat16)
        y_normed = y
    return new_residual, pre, post, comb, layer_input, y_normed


ROWS = 256
EDGES = {
    "zero": ("zero", {}),
    "large": ("large", {}),
    "duplicates": ("duplicates", {}),
    "no_clamp": ("normal", {"post_soft_clamp_limit": None}),
    "sinkhorn_0": ("normal", {"sinkhorn_iters": 0}),
    "sinkhorn_1": ("normal", {"sinkhorn_iters": 1}),
    "no_norm": ("normal", {"rmsnorm_weight": None}),
    "write_flags": ("normal", {}),
}


def compare(actual, ref):
    """Symmetric relative Frobenius distance over the whole tensor, even for long sequences."""
    if actual.shape != ref.shape or actual.dtype != ref.dtype or actual.device != ref.device:
        raise ValueError("Output and reference must match in shape, dtype, and device")
    numerator, denominator, maximum = 0.0, 0.0, 0.0
    first = None
    for start in range(0, len(ref), ROWS):
        rows = slice(start, start + ROWS)
        a, b = actual[rows].cpu().double(), ref[rows].cpu().double()
        d = a - b
        local_max = d.abs().max().item()
        if not math.isfinite(local_max):
            offset = int((~torch.isfinite(d)).flatten().to(torch.uint8).argmax())
            idx = [int(i) for i in torch.unravel_index(torch.tensor(offset), d.shape)]
            idx[0] += start
            return {"calc_diff": None, "first_nonfinite": idx, "passed": False}
        if first is None and local_max > 0:
            offset = int((d != 0).flatten().to(torch.uint8).argmax())
            idx = [int(i) for i in torch.unravel_index(torch.tensor(offset), d.shape)]
            first = {
                "index": [idx[0] + start, *idx[1:]],
                "actual": a.flatten()[offset].item(),
                "golden": b.flatten()[offset].item(),
            }
        maximum = max(maximum, local_max)
        numerator += d.square().sum().item()
        denominator += (a.square() + b.square()).sum().item()
    distance = math.sqrt(2 * numerator / denominator) if denominator else 0.0
    return {
        "calc_diff": distance,
        "max_abs": maximum,
        "first_difference": first,
        "passed": True,
    }


def write_consistency(op, data, full):
    checks = {}
    for pre, layer in ((True, False), (False, True), (False, False)):
        alt = op(**data, write_pre=pre, write_layer_input=layer)
        for name, a, b in zip(OUTPUTS, alt, full, strict=True):
            if (name == "pre" and not pre) or (name == "layer_input" and not layer):
                continue
            checks[f"{name}_pre{int(pre)}_layer{int(layer)}"] = torch.equal(
                a.cpu().contiguous().view(torch.uint8),
                b.cpu().contiguous().view(torch.uint8),
            )
    return checks


@torch.no_grad()
def evaluate(case, fixed, device, ops, variant="normal", model_op=None):
    distribution, overrides = EDGES.get(variant, (variant, {}))
    host = make(case, fixed, distribution)
    host.update(overrides)
    row = {
        "case": case.name,
        "batch": case.batch,
        "seqlen": case.seqlen,
        "tokens": case.tokens,
        "hidden": case.hidden,
        "seed": case.seed,
        "variant": variant,
        "input_sha256": digest(host),
    }
    limits = frozen_limits(case.name, variant, row["input_sha256"]) if ops else {}
    if case.hidden % 256:
        # The default CCE uses H // 256. Never evaluate a truncated projection.
        ops = {key: op for key, op in ops.items() if key != "cce"}
        row["reference"] = "frozen corrected CCE with MHC_BLOCK_H=128"
    data = move(host, device)
    del host

    if device.type == "cpu":
        ref = golden(**data)
    else:
        old = torch.npu.matmul.allow_hf32
        try:
            torch.npu.matmul.allow_hf32 = False
            ref = golden(**data)
            torch.npu.synchronize()
        finally:
            torch.npu.matmul.allow_hf32 = old

    results = {}
    for impl, op in ops.items():
        results[impl] = op(**data, write_pre=True, write_layer_input=True)
        torch.npu.synchronize()
    if model_op is not None:
        inputs = model_inputs(data)
        # Exercise both layouts accepted by the adapter on the release shapes.
        if case.batch > 1:
            inputs["residual"] = inputs["residual"].flatten(1)
        if case.batch == 1 and case.seqlen <= 128:
            inputs["post_mix"] = inputs["post_mix"].unsqueeze(-1)
        results["model"] = model_op(**inputs)
        torch.npu.synchronize()
        row["model_inputs"] = {
            "residual": list(inputs["residual"].shape),
            "post_mix": list(inputs["post_mix"].shape),
        }
    for tensors in (ref, *results.values()):
        check_shapes(case, tensors, norm=data["rmsnorm_weight"] is not None)
        if any(x is not None and x.device != device for x in tensors):
            raise ValueError("Unexpected output device")

    checks = {}
    if variant == "write_flags":
        for impl, op in ops.items():
            checks[impl] = write_consistency(op, data, results[impl])
    row["write_checks"] = checks

    metrics = {}
    for i, (name, reference) in enumerate(zip(OUTPUTS, ref, strict=True)):
        if reference is None:
            metrics[name] = {"absent": True, "passed": True}
            continue
        metric = {
            "shape": list(reference.shape),
            "dtype": str(reference.dtype),
            "numel": reference.numel(),
        }
        if not ops:
            metric["finite"] = bool(torch.isfinite(reference).all())
            metric["passed"] = metric["finite"]
        else:
            threshold = limits[name]
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError(f"Invalid frozen threshold for {case.name}/{variant}/{name}")
            metric["limit"] = threshold
            for impl, tensors in results.items():
                if impl == "model" and name not in MODEL_OUTPUTS:
                    continue  # The two skipped stores leave undefined output buffers.
                result = compare(tensors[i], reference)
                result["passed"] = result["passed"] and result["calc_diff"] <= threshold
                if impl == "model":
                    full = results["tilelang"][i]
                    result["matches_full_bits"] = all(
                        torch.equal(
                            tensors[i][j:j + ROWS].cpu().view(torch.uint8),
                            full[j:j + ROWS].cpu().view(torch.uint8),
                        )
                        for j in range(0, len(full), ROWS)
                    )
                    result["passed"] &= result["matches_full_bits"]
                metric[impl] = result
            metric["passed"] = all(metric[impl]["passed"] for impl in ops)
            if model_op is not None and name in MODEL_OUTPUTS:
                metric["passed"] &= metric["model"]["passed"]
        if variant == "duplicates":
            metric["duplicate_rows"] = {
                impl: torch.equal(tensors[i][::2].cpu(), tensors[i][1::2].cpu())
                for impl, tensors in {"golden": ref, **results}.items()
            }
            metric["passed"] &= all(metric["duplicate_rows"].values())
        metrics[name] = metric
    row["metrics"] = metrics
    row["passed"] = all(m["passed"] for m in metrics.values()) and all(
        all(group.values()) for group in checks.values()
    )
    return row


@torch.no_grad()
def check_general_api(device, op, fixed):
    """Check empty input, both mix ranks and reuse of one packed weight across T."""
    from need import pack_fn96

    # Extra rows must be ignored. Compare both public weight paths with the
    # exact FP32 head of the BF16 input, on identical data and schedules.
    raw = torch.cat([fixed["fn"], fixed["fn"][:1]]).bfloat16().to(device)
    packed = pack_fn96(raw)
    checks = {}
    for n in (0, 1, 17, 96, 97, 513):
        case = Case(1, n)
        data = move(make(case, fixed), device)
        data["fn"] = raw[:24].float()
        full = op(**data)
        check_shapes(case, full)
        data["post_mix"] = data["post_mix"].unsqueeze(-1)
        for label, fn in (("bf16", raw), ("packed", packed)):
            data["fn"] = fn
            out = op(**data)
            check_shapes(case, out)
            checks[f"T{n}_{label}"] = all(
                a.is_contiguous() and torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))
                for a, b in zip(out, full, strict=True)
            )
    return checks


def run_accuracy(args):
    """Run one CPU Golden smoke test or the full frozen 950DT accuracy suite."""
    path = args.out / "accuracy.json"
    fixed = weights()
    report = {
        "impl": "cpu" if args.cpu else "tilelang",
        "params": PARAMS,
        "weight_seed": WEIGHT_SEED,
        "weight_sha256": digest(fixed),
        "torch": torch.__version__,
        "h": H,
        "n": N,
        "standalone_sha256": need_sha(),
        "cases": [],
        "edges": [],
        "general": [],
        "api_checks": {},
        "completed": False,
        "passed": False,
    }
    save(path, report)
    ops = {}
    model_op = None
    case, variant = CASES[0], "normal"
    try:
        if args.cpu:
            device = torch.device("cpu")
            report.update(device="cpu", scope="CPU Golden smoke test only, T=16")
            jobs = [("cases", case, variant)]
        else:
            import torch_npu

            device = torch.device("npu:0")
            torch.npu.set_device(device)
            report.update(
                torch_npu=torch_npu.__version__,
                golden_hf32=False,
                device=str(device),
                visible_devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                device_name=torch.npu.get_device_properties(0).name,
                with_cce=args.with_cce,
                scope="NPU Golden with frozen CCE error limits",
            )
            ops["tilelang"] = get_op("tilelang")
            model_op = get_op("model")
            if args.with_cce:
                ops["cce"] = get_op("cce")
            jobs = [("cases", c, "normal") for c in CASES]
            jobs += [("edges", c, edge) for c in CASES[:2] for edge in EDGES]
            if args.general:
                jobs += [("general", c, "normal") for c in GENERAL_CASES]

        for group, case, variant in jobs:
            case_weights = fixed if case.hidden == H else weights(case.hidden)
            use_model = group == "cases" and (case in RELEASE_CASES or args.model_perf)
            row = evaluate(case, case_weights, device, ops, variant, model_op if use_model else None)
            report[group].append(row)
            save(path, report)
            print(
                report["impl"],
                case.name,
                variant,
                "PASS" if row["passed"] else "FAIL",
                row["input_sha256"],
                file=sys.stderr,
                flush=True,
            )
        if args.general:
            variant = "general_api"
            report["api_checks"] = check_general_api(device, ops["tilelang"], fixed)
    except Exception as exc:
        report["error"] = {"case": case.name, "variant": variant, "message": str(exc)}
        save(path, report)
        raise
    report["completed"] = True
    report["passed"] = all(
        r["passed"] for group in ("cases", "edges", "general") for r in report[group]
    ) and all(report["api_checks"].values())
    save(path, report)
    return 0 if report["passed"] else 1


# Frozen 950DT calibration from the corrected CCE kernel (FP32 Golden, HF32 off).
# For every case and variant store the CPU input digest, then the CCE calc_diff
# in OUTPUTS order. No candidate run can change its own acceptance threshold.
# The last entry is absent when RMSNorm is disabled.
# fmt: off
_CCE_BASELINE = {
    ('decode_b1_s16', 'normal'): (
        '2bc04d3cc30da3675651986595ac1861e8037ddc7e8459338955e4ae7857be64',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.137511887730425e-05, 0.0006211430661850709, 0.0010246651501819107),
    ),
    ('decode_b1_s32', 'normal'): (
        '83d745f4259e7edc60e084b3d70f6e1923c14de2ac930bc589964f237ede4cbc',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.085701196369206e-05, 0.0006321183667194166, 0.0009858605063270607),
    ),
    ('decode_b1_s64', 'normal'): (
        'f7017268919ce093c85c37b54b5c87dc4dee958f52bb1bfef6e8596bb19ac520',
        (0.0, 0.00012894162451561184, 7.674990588295215e-05, 9.586489209876087e-05, 0.0006154679629105868, 0.0009941435382719531),
    ),
    ('decode_b1_s96', 'normal'): (
        '467c0146c1c2e7b42761eb756977c065ccea0878e6069951e1fa1965cc827c5b',
        (0.0, 0.00012954734825610238, 7.322820267295138e-05, 9.174687960621679e-05, 0.0005698552709076069, 0.0010373723304606512),
    ),
    ('decode_b1_s128', 'normal'): (
        'a434932384a164b573c1e31753d1472644e5a31e07a2902e3ab88d3446a120cb',
        (0.0, 0.000131805809106628, 8.54811527145514e-05, 8.741976177459533e-05, 0.0005918529717898492, 0.0009351686633743994),
    ),
    ('decode_b64_s4', 'normal'): (
        'ce78c2fb34f1a168a1f739d7d3b81e6bcffd935f32bcffbcc893e69e95d337ce',
        (0.0, 0.00012779194598451553, 7.554755982871049e-05, 8.869137234508006e-05, 0.0005904551774952751, 0.0009509237812946426),
    ),
    ('decode_b96_s1', 'normal'): (
        '0c1755272bdddd465e3a3b5ee3f434dc9f0b2769b386a430781fa06c0822aef6',
        (0.0, 0.00014479669709729562, 7.774060752221291e-05, 9.576598390822086e-05, 0.000638332891530305, 0.0010087809293785586),
    ),
    ('decode_b128_s2', 'normal'): (
        'd752a6b0581ff834ca606e37ab222a6d2c477fbadff73948bdb82d1b3980a92d',
        (0.0, 0.00013976961370882086, 7.813547835239244e-05, 9.019841170008156e-05, 0.0006165813475591382, 0.0009808353585416011),
    ),
    ('decode_b256_s1', 'normal'): (
        '45932801ca58378371796dc918e83cc22e3f9861c2a2f9ac8e60c49990578950',
        (0.0, 0.0001343514538232326, 7.554791903935578e-05, 8.749707909373755e-05, 0.0006236548113647784, 0.0009871131321307015),
    ),
    ('prefill_b1_s4096', 'normal'): (
        'e866e30384236fa10d137a1236079d7b476056135f63edf0c6359b362bf58ba5',
        (0.0, 0.0001344396392238416, 7.562555161215468e-05, 8.95441137170362e-05, 0.0006028774188626899, 0.0009667076056476077),
    ),
    ('prefill_b1_s8192', 'normal'): (
        '82035f7eed7843f5b956f585222f3634f3aeff4007c74ea45b1bbd3894512511',
        (0.0, 0.00013399294722990244, 7.532386762237817e-05, 8.94625600030975e-05, 0.0006019061495003137, 0.0009740648491314835),
    ),
    ('prefill_b1_s16384', 'normal'): (
        'b60095f4f3198f5ca486b9d56c694c4c440f319b25206f69455e7c4d313d4478',
        (0.0, 0.00013464942326731584, 7.537960051981923e-05, 8.985654291778968e-05, 0.0006056834549152775, 0.0009787165828935634),
    ),
    ('decode_b1_s16', 'zero'): (
        '957b2069bb8261b5d060f3ce25a8eddbcebc1faa4e676ec85e4fbaf09b8e6179',
        (0.0, 0.0, 0.0, 1.588862231672239e-07, 0.0, 0.0),
    ),
    ('decode_b1_s16', 'large'): (
        'ba58b01b93038b223fe3c0c0cb78506421a1493a7dd1600703d8f821b5afde4d',
        (0.0, 0.00017017075542218537, 7.955629462014345e-05, 9.175631742300104e-05, 0.0006364641135938056, 0.0010916746514875138),
    ),
    ('decode_b1_s16', 'duplicates'): (
        '1a06fef2f719c978d622bf04ff4cd3ee209f07c6de7e82c97b314aa4e6852688',
        (0.0, 0.00013993674262489003, 8.352114797410628e-05, 8.894736181519106e-05, 0.0006555791198422606, 0.0010039037677231392),
    ),
    ('decode_b1_s16', 'no_clamp'): (
        '8884a5b1385c890be452677201dd8f4c7706453070da451ee8525b361d153952',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.137511887730425e-05, 0.0006211430661850709, 0.0010246651501819107),
    ),
    ('decode_b1_s16', 'sinkhorn_0'): (
        '823110f6f94d3b39569335111727f085e69da0b3f6df749565f4e03ec0b28d9e',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.862071747365647e-05, 0.0006211430661850709, 0.0010246651501819107),
    ),
    ('decode_b1_s16', 'sinkhorn_1'): (
        'cd47f6d5c2a7995dab3eda8ee5ea1ccb0638822e1737f3b44d720577804360fc',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.862071747365647e-05, 0.0006211430661850709, 0.0010246651501819107),
    ),
    ('decode_b1_s16', 'no_norm'): (
        '6f35fcd615d2518454d3fcce957d13aee17bfc805d775ad197f76bc221feb556',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.137511887730425e-05, 0.0006211430661850709, None),
    ),
    ('decode_b1_s16', 'write_flags'): (
        '2bc04d3cc30da3675651986595ac1861e8037ddc7e8459338955e4ae7857be64',
        (0.0, 0.00016761996649544786, 7.91500434412856e-05, 9.137511887730425e-05, 0.0006211430661850709, 0.0010246651501819107),
    ),
    ('decode_b1_s32', 'zero'): (
        '33cdec316c38460f9284ec8c540ea29e2c66bb514b118e9073981c9086e0e6f0',
        (0.0, 0.0, 0.0, 1.588862231672239e-07, 0.0, 0.0),
    ),
    ('decode_b1_s32', 'large'): (
        'f3fc7abd8a0701f52e9a3f942b9a0172b88195855590684dfb89c69715feaa0b',
        (0.0, 0.00012620446656137942, 7.391950744762413e-05, 9.177873997058294e-05, 0.000618065291953137, 0.0009482071326356468),
    ),
    ('decode_b1_s32', 'duplicates'): (
        'f01d9907f49d6229d4815295d30c6f3c217078dd3b106af248f0232b33f85c4f',
        (0.0, 0.00013285088685251295, 7.974850818387348e-05, 8.705438940356157e-05, 0.0006554831530139122, 0.0010082339925634514),
    ),
    ('decode_b1_s32', 'no_clamp'): (
        '9c13c975d2cc843892329140ccf9646ae638eb37e51be10be5014b1f2be7a8b4',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.085701196369206e-05, 0.0006321183667194166, 0.0009858605063270607),
    ),
    ('decode_b1_s32', 'sinkhorn_0'): (
        '65061cb04085d8c4ca2be1fed4580139cf9ac5044aa60a38e9327463dec3d715',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.214320719028411e-05, 0.0006321183667194166, 0.0009858605063270607),
    ),
    ('decode_b1_s32', 'sinkhorn_1'): (
        'f5fba9a5052dc7f7792696f35859c5b285d0a698846a694609d340a10fdf79eb',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.214320719028411e-05, 0.0006321183667194166, 0.0009858605063270607),
    ),
    ('decode_b1_s32', 'no_norm'): (
        '7b799d5ab5aad8d526b5e1e800f90b1a2f5f5b5ec99a1a0faa6c3c910e69da75',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.085701196369206e-05, 0.0006321183667194166, None),
    ),
    ('decode_b1_s32', 'write_flags'): (
        '83d745f4259e7edc60e084b3d70f6e1923c14de2ac930bc589964f237ede4cbc',
        (0.0, 0.00012719822074302658, 7.371618489675226e-05, 9.085701196369206e-05, 0.0006321183667194166, 0.0009858605063270607),
    ),
}
# fmt: on


# Additional input hashes and six CCE distances. H % 256 == 128 uses MHC_BLOCK_H=128.
# The original benchmark set and its thresholds stay independent of these cases.
# fmt: off
_GENERAL_BASELINE = {
    (1, 7168): (
        "deff0880d8235c06659598344bda1752003b4b944a477d8b0d1aa4461983d218",
        (0.0, 0.00017588814539900265, 0.0001297414061516919, 9.041161600271184e-05, 0.0008083146943930941, 0.0012168259365738726),
    ),
    (2, 7168): (
        "ab67ac90acda3dc41051d63c7125298939a959d7e0d29e0575347ebff111ba88",
        (0.0, 0.000103313818409194, 7.932273128321596e-05, 0.00010224606197453841, 0.00042572888818981835, 0.0006136218478946084),
    ),
    (3, 7168): (
        "38824c21772083cb39dd82b4a64471d00611c73b0fdd81d25e69ab41d041f35f",
        (0.0, 0.00012688237593103482, 0.00012558574168795834, 7.563796564786234e-05, 0.000649440881570693, 0.0008521136634640418),
    ),
    (4, 7168): (
        "7cca380e07e82612ed9d73706082e02289c02d6dcfd8eddd149feb0f6c34c506",
        (0.0, 6.276409616378285e-05, 9.455482016008673e-05, 9.583018267800576e-05, 0.000361050246414606, 0.000474554685244314),
    ),
    (5, 7168): (
        "23bb3ac2499ad23a534532b21723f55cf5243cae1cc18afd6f4e29abb9b59a24",
        (0.0, 0.0001839132047742796, 7.301338009339102e-05, 9.250646400049829e-05, 0.000606741331774726, 0.0012227211726040512),
    ),
    (6, 7168): (
        "2233b7b39634eec6a20978f7a98bb91b66e17ae2a9f10740378418f0fead19b5",
        (0.0, 0.0001125017450923309, 8.143137508886502e-05, 8.692782370517216e-05, 0.0004849034422741112, 0.001098109114900014),
    ),
    (7, 7168): (
        "4e680f65cba842762e45609ac958a3d23cc80336f190d4de3c164e7f6059077b",
        (0.0, 0.00011843397682840585, 9.30041047427067e-05, 7.786878797619774e-05, 0.0005774539422742397, 0.0008730722401777921),
    ),
    (8, 7168): (
        "e46c6b5a1f8cdb711463c422853d999ee3ec1ca0734889c6fb246a7c5262b32d",
        (0.0, 0.0001299259610255489, 6.442963385951428e-05, 9.593289317242349e-05, 0.0005886840723998622, 0.0008219569193199576),
    ),
    (9, 7168): (
        "4ccf0969c0c6aa1eabe44307b08a1fe33e8a578a7d2c83cc254136dd452f01c5",
        (0.0, 0.0001284010503303114, 6.774112840808049e-05, 0.00010275582864898962, 0.0005665163031051889, 0.0008646759154270626),
    ),
    (10, 7168): (
        "9ce191989b40234f0bb2c63eb08af171e61dbc0439a7055fc07feb435c95b2ee",
        (0.0, 0.00017134044353365, 7.481909315800204e-05, 8.432958821576733e-05, 0.0005799570384312762, 0.0008733037276345268),
    ),
    (11, 7168): (
        "ba813b002e7ad0a9f819df9eea9d8a415dfb8892610a788938dafc48cabe8999",
        (0.0, 0.0001557717662078602, 0.00010152441906783584, 9.700748027991682e-05, 0.0006567219603575612, 0.0011674677224507448),
    ),
    (12, 7168): (
        "0f9dd51ac620b62af5ea1066996a630db647d0161456daee0529568798ad3613",
        (0.0, 0.00011478185127796228, 7.405677507253913e-05, 8.263729212509113e-05, 0.000596769286820481, 0.0009116002811797144),
    ),
    (13, 7168): (
        "d8f16a7c6b307b95e5ce1209f3e62632590e173a8faf383ba60aac5472cf758a",
        (0.0, 0.00010711003272051069, 6.97194918538647e-05, 7.968278301451645e-05, 0.0005146994046191825, 0.0008488755201152948),
    ),
    (14, 7168): (
        "e9930f9ba7cec2de25ddf3703eb8e4160f338a562e165ac667bbf5d536518124",
        (0.0, 0.0001345342608127496, 7.08423254808697e-05, 0.0001058277505859711, 0.0005871741195115798, 0.0010415637871216436),
    ),
    (15, 7168): (
        "379af8ee356a83e34fcc6d410b94ae73027289b37f4fa101deb13bfa631b73a9",
        (0.0, 0.0001310339573605584, 7.386211968099536e-05, 0.00010162897932011468, 0.0005984603773663724, 0.0008839665883297223),
    ),
    (17, 7168): (
        "d43aa77af6edad7a85012ba3dc30012169060c1b94d22d9a2435bca624ac1fd1",
        (0.0, 0.00015374982045304714, 5.985014330609816e-05, 8.370031327981263e-05, 0.0006715002165980535, 0.0010093409875109203),
    ),
    (31, 7168): (
        "f303c1323a13f86db2decc3bbe6251030333dd5e3fc1eb803a6b349fcaf6a58a",
        (0.0, 0.0001374108217168791, 7.67786566710598e-05, 8.456784014833662e-05, 0.000554320015878279, 0.00087274968998088),
    ),
    (33, 7168): (
        "6ad802faeba21a6459b264e594810e906794342e12f138fd2cf46877bc2bafd2",
        (0.0, 0.00011978064226962847, 8.162212578858072e-05, 9.102970407185499e-05, 0.0005952074361152866, 0.0009653306683151092),
    ),
    (48, 7168): (
        "5fc08e194a7b254ad6ef0a125dbb956c604f376fccf27b9b5f005a3b45e001e4",
        (0.0, 0.000140933533220636, 7.18352257482247e-05, 8.7988374295909e-05, 0.0006478300960356518, 0.0009763276203006216),
    ),
    (63, 7168): (
        "47bf85071e2c703a4392b164c5b62cc2291f5e183df0b38354890255b787bc99",
        (0.0, 0.00012781617988081388, 7.434231072824068e-05, 8.8216090619916e-05, 0.000590018597934011, 0.0009880559725985454),
    ),
    (65, 7168): (
        "84b408ddc4c2aa9c4e77899cbdb9bdd9710d5144270c1a170ad419dd880407da",
        (0.0, 0.0001349857378145133, 7.458026040775971e-05, 8.509691354875043e-05, 0.0005775250544468093, 0.0009225473337894534),
    ),
    (80, 7168): (
        "91b99a2d5f3ee1562a61000f45f194563bc1d596207ad6942c6e756dc73377c5",
        (0.0, 0.00014014398733183965, 7.24879807351701e-05, 9.091322548684472e-05, 0.0006264326713646266, 0.0009682480827820098),
    ),
    (95, 7168): (
        "92de7e318df68011ce487f47276fdd30f1fd2524d0268628fff7f0ea24e6e0e2",
        (0.0, 0.00013359803186672165, 7.701533448246642e-05, 8.791386184080537e-05, 0.0006144796221646535, 0.0009413292183127202),
    ),
    (97, 7168): (
        "641650fb58a343348286f06c8026247da67a2fb3f603c03c6b6766a64faefae5",
        (0.0, 0.00014129410415865884, 6.964711919137208e-05, 8.911649939342294e-05, 0.0006266675671435534, 0.000991960737042365),
    ),
    (127, 7168): (
        "b1610bc6fa365ab785c81bf4b092d3ae0d1bf843a845288f9ae8ea935a1ea30b",
        (0.0, 0.00014405654684458577, 7.037061683528323e-05, 8.912700385376972e-05, 0.000660442342926654, 0.0010531088209645811),
    ),
    (129, 7168): (
        "3dcaccf2fe6078406ca3fb04561956dbf5401e8d27d36d55b8581045c18bba75",
        (0.0, 0.0001248827444779363, 7.640202657484235e-05, 8.881266887249354e-05, 0.0005718380641683669, 0.0009561510766924146),
    ),
    (192, 7168): (
        "09d5ddd113543d27a92cf25042ac93c9ef2e13facc8b5c86231b74b2c494d785",
        (0.0, 0.00013199738725903234, 7.446252122597866e-05, 8.784800012520332e-05, 0.0006052720531377629, 0.0009564098134070273),
    ),
    (255, 7168): (
        "6be140d4ef2b4194ce924291bbc86ebbc53ea6708da22a768c2fd7181d68e6bb",
        (0.0, 0.00013673807463673266, 7.333268362066872e-05, 8.879038047808484e-05, 0.0006104574068829301, 0.0009600158945278626),
    ),
    (257, 7168): (
        "734a1433e58d74ffc6356991617f39c80c675ca3fdf78852cdc67e88cb98ddf6",
        (0.0, 0.00014700473634016831, 7.221442072178019e-05, 9.221165697744761e-05, 0.0006201441186250721, 0.0009893811886304564),
    ),
    (511, 7168): (
        "e72adae68d44c2cf4f6b502b185a7542f1315cc57f01f2e32063786cb9ed8a19",
        (0.0, 0.00013253001767200175, 7.240676305857482e-05, 8.874212965619391e-05, 0.0006016270049520608, 0.0009710950300960299),
    ),
    (512, 7168): (
        "469e99302ddef3b6374848d83ceb169a2bc1b15df0f4ddd3c53a901fa93a7cd5",
        (0.0, 0.0001308361385033965, 7.484801829386433e-05, 8.923368252441095e-05, 0.0005966686841553095, 0.0009639887576170066),
    ),
    (513, 7168): (
        "83bec22f55122c92baf9ca2398a6ff5a994ee13794f992d1cd208467c961dfff",
        (0.0, 0.000130575918353919, 7.755140844289282e-05, 8.823180525424939e-05, 0.0005803405701075103, 0.0009385623046079595),
    ),
    (1025, 7168): (
        "80c306a2dc4a5ad6b5c4203a0b1736bc01478411411ecbb22133c384b5d2042e",
        (0.0, 0.00013571353797799834, 7.356327381037368e-05, 8.919780282570397e-05, 0.0006043716125485358, 0.0009800274718287161),
    ),
    (4097, 7168): (
        "be6e2efca71b2831e516cd210c94176aca9f3673bf95a9f1b7b6eaea72d57d95",
        (0.0, 0.00013246906933996204, 7.488435900669617e-05, 8.909443785567809e-05, 0.000597821386981037, 0.0009632728793665265),
    ),
    (16385, 7168): (
        "fc65d40828ecf5e99b77cfbc28047f696289a2b501678060a0265f3de0997ddd",
        (0.0, 0.00013464664500294096, 7.58553269577181e-05, 8.91651427904431e-05, 0.0006057282522140132, 0.0009729250863309012),
    ),
    (19, 256): (
        "5f490d1307b17c3092c91bca85a80527ca04b7adddf9a731b6ef5253e5198f45",
        (0.0, 1.8693456940211985e-05, 2.8730084129961272e-05, 5.7898654074723494e-05, 0.00024488977966691396, 0.00032891669809310156),
    ),
    (97, 4096): (
        "863a3876ce6d95e54a56603c1d2d6ac1c7640948287d3b5be4dd7e068a7a8012",
        (0.0, 1.1615147641788948e-05, 0.0001266712787129902, 4.1752520056418695e-05, 0.00016596282040161762, 0.00024399481018257013),
    ),
    (257, 8192): (
        "d014ba3ab452dd7a422aa1d31bc8b0ef8ea7e84ab6b49255a82ca2f7bbf3f91d",
        (0.0, 3.851359166062932e-05, 0.00013057085995375774, 0.00014197853909687496, 0.00033013775150848363, 0.0004652325787378723),
    ),
    (513, 9216): (
        "0e0451a241f254b3ab9b769cc1980f2b1c8210ad5e6389a3caf2927f98420c90",
        (0.0, 8.121733096987628e-05, 7.298170034853593e-05, 0.00012447354746998192, 0.0004826463878770868, 0.0007136743738608869),
    ),
    (257, 16384): (
        "8559653bbab4b042c764d79b9e7d84c68c8be06785ec48cd3a29b2aeee3f8716",
        (0.0, 5.2664452291325875e-05, 8.033567021324858e-05, 0.00026732849803872533, 0.00037556410985543155, 0.0005399487942247459),
    ),
    (257, 65536): (
        "897bd79696c38950ed5e5c4a5924a01972eb4539f0e344b9941eda1e1bbafdde",
        (0.0, 5.630613304126686e-05, 0.00013092094066945054, 0.00031896666090599736, 0.00038265592835534423, 0.0005512649817513438),
    ),
    (1, 128): (
        "8c3dc899972e2c0fb0b75a015a9ce7a45ef5fed36d92646df43104f5e570e71b",
        (0.0, 2.9725761385552178e-05, 1.643315297958702e-05, 0.00010095964694089869, 0.000746578485795242, 0.001067515461314454),
    ),
    (7, 384): (
        "36caf1ec943adc9db41eb8246162993d59a0c8eefc15d74d9b4f2821f51ac7ac",
        (0.0, 0.00010030256890529741, 2.5625098366480235e-06, 3.876399652752883e-05, 0.0004607935450969675, 0.0008202113470799535),
    ),
    (257, 8064): (
        "75ecead6196bb67bc5343e12d8fb73abbac52cfcd3e086c0da5a674fad0d1409",
        (0.0, 0.00011756945200476584, 8.095829805200035e-06, 0.00016945198426296813, 0.0005845770976152296, 0.0009109464209962179),
    ),
    (257, 16512): (
        "054018734699e2edac0978fce27ec2216f5203c0370c0a9f003f637accf0fc79",
        (0.0, 0.00010653490787253997, 9.688423029148124e-05, 0.0002151659174953288, 0.0005564719324339754, 0.0008219657476229872),
    ),
    (257, 65408): (
        "d4790869a86edde8e63a51224dcb103001d9be4159e14db762766c974ec86cbc",
        (0.0, 7.914408479956325e-05, 0.00015936462603824753, 0.0002453574675804548, 0.00046371622724403037, 0.0006750454297753125),
    ),
}
# fmt: on
GENERAL_CASES = tuple(Case(1, t, h) for t, h in _GENERAL_BASELINE)
_CCE_BASELINE.update({(c.name, "normal"): _GENERAL_BASELINE[c.tokens, c.hidden] for c in GENERAL_CASES})


def frozen_limits(case, variant, input_sha256):
    expected, diffs = _CCE_BASELINE[case, variant]
    if input_sha256 != expected:
        raise ValueError(
            f"Input mismatch for {case}/{variant}. Check the CPU RNG, dtype and seed. "
            "The reference inputs were generated with PyTorch 2.13.0."
        )
    return {
        name: d + max(1e-7, 0.01 * d)
        for name, d in zip(OUTPUTS, diffs, strict=True)
        if d is not None
    }


# Device isolation, msprof collection and full-call statistics.
def _parse_smi(text):
    devices = {}
    current = None
    in_process_list = False
    for line in text.splitlines():
        if "Process id" in line:
            in_process_list = True
        parts = [part.strip() for part in line.split("|")[1:-1]]
        if not parts:
            continue
        if in_process_list:
            if len(parts) >= 4 and parts[0].isdigit() and parts[1].isdigit():
                i = int(parts[0])
                if i in devices:
                    devices[i]["pids"].append(int(parts[1]))
        elif parts[0].isdigit() and len(parts) >= 4 and "950DT" in parts[1]:
            current = int(parts[0])
            devices[current] = {"healthy": parts[2] == "OK", "pids": []}
        elif current is not None and "/" in parts[-1]:
            values = re.search(
                r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*$", line.replace("|", " ")
            )
            if values:
                util, used, cap = map(int, values.groups())
                devices[current].update(used=used, capacity=cap, util=util)
            current = None
    if not in_process_list or not devices or any("used" not in c for c in devices.values()):
        raise ValueError("Incomplete npu-smi data, cannot establish idle state")
    return devices


def is_idle(card):
    return (
        card["healthy"]
        and not card["pids"]
        and card["util"] == 0
        and card["used"] < 0.1 * card["capacity"]
    )


def snapshot():
    return _parse_smi(subprocess.check_output(["npu-smi", "info"], text=True, timeout=30))


# Full calls with the selected output policy and independent warmup each round.
PERF_RUN = {"warmup": 20, "iterations": 200, "rounds": 3}


def cce_schedule(tokens, cores=32, norm=True):
    blocks = (tokens + 3) // 4
    if blocks <= 4:
        for split in (4, 2):
            if 28 % split == 0 and blocks * split <= cores:
                names = [f"mhc_split_stage{i}_kernel" for i in range(1, 4 if norm else 3)]
                return {
                    "kernels": names,
                    "split": split,
                    "grid": blocks * split,
                    "waves": 1,
                }
    grid = min(cores, blocks)
    return {
        "kernels": ["mhc_post_pre_full_kernel"],
        "split": 1,
        "grid": grid,
        "waves": (blocks + grid - 1) // grid,
    }


def _tilelang_kernels(case):
    # Guard the release contract independently of the operator's dispatch.
    # These traces can also be read offline without importing TileLang.
    if case in RELEASE_CASES:
        return ["mhc_pre_kernel"]
    if case.tokens == 0:
        return []
    from need import _launch_plan

    span, _ = _launch_plan(case.tokens, case.hidden)
    return ["mhc_pre_kernel"] * ((case.tokens + span - 1) // span)


def _profile_case(torch, mstx, op, case, fixed, manifest, path, reference):
    host = make(case, fixed)
    sha = digest(host)
    if reference.get(case.name) != sha:
        raise ValueError(f"Input differs from accuracy run: {case.name}")
    inputs = move(host, "npu:0")
    del host
    if manifest["model_perf"]:
        inputs = model_inputs(inputs)
        if manifest["impl"] == "cce":
            inputs.update(rmsnorm_scale=None, write_layer_input=False, write_pre=False)
    else:
        inputs.update(write_layer_input=True, write_pre=True)
    schedule = (
        cce_schedule(case.tokens, manifest["cube_cores"])
        if manifest["impl"] == "cce"
        else {"kernels": _tilelang_kernels(case)}
    )
    record = dict(
        case=case.name,
        batch=case.batch,
        seqlen=case.seqlen,
        tokens=case.tokens,
        input_sha256=sha,
        markers=[],
        **schedule,
    )
    print("PROFILE", case.name, record["kernels"], flush=True)
    for r in range(1, manifest["rounds"] + 1):
        for _ in range(manifest["warmup"]):
            output = op(**inputs)
            del output
        torch.npu.synchronize()
        tag = f"mhc_pre/{manifest['impl']}/{case.name}/round{r}"
        handle = mstx.range_start(tag)
        begin = time.time_ns()
        for _ in range(manifest["iterations"]):
            output = op(**inputs)
        torch.npu.synchronize()
        end = time.time_ns()
        mstx.range_end(handle)
        check_shapes(case, output)
        del output
        record["markers"].append({"tag": tag, "start_ns": begin, "end_ns": end})
    manifest["cases"].append(record)
    save(path, manifest)


def _verified_inputs(folder, model_perf=False):
    accuracy = json.loads((folder.parent / "accuracy.json").read_text())
    cases = accuracy["cases"]
    if accuracy["standalone_sha256"] != need_sha():
        raise ValueError("need.py changed after accuracy testing")
    refs = {r["case"]: r["input_sha256"] for r in cases if r["passed"]}
    if (
        not accuracy["passed"]
        or not accuracy["completed"]
        or len(cases) != len(CASES)
        or set(refs) != set(BY_NAME)
    ):
        raise ValueError("Incomplete or failed accuracy run")
    if model_perf:
        for case in cases:
            for name in MODEL_OUTPUTS:
                checked = case["metrics"][name].get("model", {})
                if not checked.get("passed") or not checked.get("matches_full_bits"):
                    raise ValueError(f"Missing GLM validation for {case['case']} {name}")
    return refs


def perf_worker(args):
    folder = Path(args.out)
    refs = _verified_inputs(folder, args.model_perf)
    if args.impl not in ("cce", "tilelang"):
        raise ValueError("Invalid profiling implementation")
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        raise ValueError("Restrict profiling to one device")
    import torch_npu
    from torch_npu.npu.mstx import mstx

    torch.npu.set_device("npu:0")
    torch.set_num_threads(6)
    props = torch.npu.get_device_properties(0)
    manifest = {
        "impl": args.impl,
        "model_perf": args.model_perf,
        "write_pre": not args.model_perf,
        "write_layer_input": not args.model_perf,
        "standalone_sha256": need_sha(),
        "pid": os.getpid(),
        **PERF_RUN,
        "weight_seed": WEIGHT_SEED,
        "params": dict(PARAMS, rmsnorm_scale=None) if args.model_perf else PARAMS,
        "device": props.name,
        "physical_device": int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]),
        "cube_cores": int(props.cube_core_num),
        "vector_cores": int(props.vector_core_num),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "tl_kernels": ["mhc_pre_kernel"] if args.impl == "tilelang" else None,
        "cases": [],
        "complete": False,
    }
    path = folder / "manifest.json"
    save(path, manifest)
    op = get_op("model" if args.model_perf and args.impl == "tilelang" else args.impl)
    with torch.no_grad():
        fixed = weights()
        for case in CASES:
            _profile_case(torch, mstx, op, case, fixed, manifest, path, refs)
    manifest["complete"] = True
    save(path, manifest)


def _export_if_missing(profiles, folder):
    if list(profiles.rglob("op_summary*.csv")):
        return
    roots = [d for d in profiles.glob("PROF_*") if d.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"msprof did not produce a unique PROF_* directory in {profiles}")
    with (folder / "export.log").open("w") as log:
        subprocess.run(
            ["msprof", "--export=on", "--type=text", f"--output={roots[0]}"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _header(name):
    name = name.strip().lower().replace("μs", "us").replace("µs", "us")
    return re.sub(r"[\s_]+", "_", name.removesuffix("(us)").strip())


def _get(row, *names):
    for key in names:
        value = row.get(key, "")
        if value.lower() not in {"", "n/a", "na", "-", "--", "none"}:
            return value
    return None


def _number(row, *names, ratio=False):
    text = _get(row, *names)
    if text is None:
        return None
    val = float(text[:-1]) / 100 if ratio and text.endswith("%") else float(text)
    if not math.isfinite(val) or val < 0 or (ratio and val > 1):
        raise ValueError(f"invalid {names[0]} {text!r}")
    return val


def _host_launch_times(root, impl):
    """Match a device task to its host launch for comparisons with host markers."""
    traces = list(Path(root).rglob("msprof_2*.json"))
    if not traces:
        return None  # Older CSV-only exports still use the strict timestamp check.
    if len(traces) != 1:
        raise ValueError("Expected a single msprof timeline per worker")
    events = json.loads(traces[0].read_text())
    tag = "Node@launch" if impl == "cce" else "AscendCL@aclrtLaunchKernelWithHostArgs"
    launches = {}
    for event in events:
        if event["name"] == tag:
            cid = event["args"]["connection_id"]
            if cid in launches:
                raise ValueError(f"Duplicate host launch ID {cid}")
            launches[cid] = int(Decimal(event["ts"]) * 1000)
    times = {}
    for event in events:
        args = event.get("args", {})
        if event.get("ph") == "X" and "Task Id" in args:
            key = (args["Physic Stream Id"], args["Task Id"], event["name"], Decimal(event["ts"]))
            if key in times:
                raise ValueError(f"Duplicate device task {key}")
            times[key] = launches.pop(args["connection_id"])
    return times


def _read_tasks(root, targets, launch_times=None):
    files = sorted(Path(root).rglob("op_summary*.csv"))
    if not files:
        raise FileNotFoundError(f"No op_summary CSV under {root}")
    matched = []
    names = set()
    all_tasks = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            rows.fieldnames = [_header(h) for h in (rows.fieldnames or [])]
            for raw in rows:
                row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
                label = " ".join(
                    row.get(k, "") for k in ("op_name", "op_type", "kernel_name", "name")
                )
                if len(names) < 8:
                    names.add(label[:120])
                start = _get(row, "task_start_time")
                if not start or not Decimal(start).is_finite():
                    raise ValueError(f"missing Task Start Time at {path}:{rows.line_num}")
                stamp = Decimal(start)
                name = row.get("op_name", "")
                if launch_times is None:
                    launch_ns = int(stamp * 1000)
                else:
                    key = (int(row["stream_id"]), int(row["task_id"]), name, stamp)
                    if key not in launch_times:
                        raise ValueError(f"Missing or ambiguous msprof launch for {key}")
                    launch_ns = launch_times.pop(key)
                row["_launch_ns"] = launch_ns
                all_tasks.append(
                    (
                        launch_ns,
                        name,
                        row.get("task_type", ""),
                    )
                )
                hits = [k for k in targets if k.lower() in label.lower()]
                if not hits:
                    continue
                if len(hits) != 1:
                    raise ValueError(f"ambiguous kernel at {path}:{rows.line_num} ({hits})")
                if not _get(row, "stream_id"):
                    raise ValueError(f"missing Stream ID at {path}:{rows.line_num}")
                matched.append((stamp, hits[0], row))
    if launch_times:
        raise ValueError("Unmatched device tasks in msprof timeline")
    if not matched:
        raise ValueError(
            f"No matching kernels for {sorted(targets)}. Example op names {sorted(names)}"
        )
    if len({(r.get("device_id"), r["stream_id"]) for _, _, r in matched}) > 1:
        raise ValueError("multiple devices or streams in measured kernels")
    matched.sort(key=lambda t: t[0])
    end = None
    for start, kernel, row in matched:
        # Decimal retains sub-microsecond precision with epoch timestamps.
        if end is not None and start < end - Decimal("0.001"):
            raise ValueError(f"overlapping or duplicate {kernel} at {start}")
        if not _number(row, "task_duration"):
            raise ValueError(f"missing or zero Task Duration for {kernel} at {start}")
        end = start + Decimal(row["task_duration"])
    return matched, sorted(all_tasks)


def _stage(row):
    mte2 = _number(row, "aiv_mte2_ratio", ratio=True)
    if mte2 is None:
        raise ValueError("missing aiv_mte2_ratio in measured PipeUtilization task")
    return {
        "us": float(row["task_duration"]),
        "block_dim": _get(row, "block_dim", "block_num"),
        "mix_block_num": _get(row, "mix_block_num"),
        "aiv_us": _number(row, "aiv_time", "aiv_total_time"),
        "mte2": mte2,
    }


def _complete(stages):
    # Only split calls require AIV time. Weight within a call before taking medians.
    us = float(sum(Decimal(str(s["us"])) for s in stages))
    if len(stages) == 1:
        return {"us": us, "mte2": stages[0]["mte2"]}
    if any(s["aiv_us"] is None for s in stages):
        raise ValueError("missing AIV time for a multi-kernel call")
    total = math.fsum(s["aiv_us"] for s in stages)
    if total <= 0:
        raise ValueError("non-positive AIV time for a multi-kernel call")
    busy = math.fsum(s["aiv_us"] * s["mte2"] for s in stages)
    return {"us": us, "mte2": busy / total}


def _summary(kernel, samples):
    summary = {"kernel": kernel, "calls": len(samples)}
    for key in ("block_dim", "mix_block_num"):
        unique = {s[key] for s in samples}
        if len(unique) != 1:
            raise ValueError(f"changing {key} for {kernel} within one case")
        summary[key] = unique.pop()
    for key in ("us", "mte2"):
        values = [s[key] for s in samples]
        summary[key] = None if None in values else median(values)
    return summary


def _check_windows(folder, manifest, tasks):
    """Count all tasks in host windows, including any unrelated launches."""
    windows = []
    last_end = 0
    for case in manifest["cases"]:
        if len(case["markers"]) != manifest["rounds"]:
            raise ValueError(f"Incomplete marker list for {case['case']}")
        expected = case["kernels"] * manifest["iterations"]
        for i, marker in enumerate(case["markers"], 1):
            start, end = marker["start_ns"], marker["end_ns"]
            tag = f"mhc_pre/{manifest['impl']}/{case['case']}/round{i}"
            if marker["tag"] != tag or not last_end <= start < end:
                raise ValueError(f"Misordered profiling window {tag}")
            last_end = end
            names = [name for t, name, _ in tasks if start <= t < end]
            valid = len(names) == len(expected) and all(
                k in label for k, label in zip(expected, names)
            )
            windows.append(
                {
                    "tag": tag,
                    "tasks": len(names),
                    "valid": valid,
                    "counts": dict(Counter(names)),
                }
            )
    invalid = [w["tag"] for w in windows if not w["valid"]]
    save(
        folder / "windows.json",
        {
            "count": len(tasks),
            "task_types": dict(Counter(row[2] for row in tasks)),
            "windows": windows,
            "passed": not invalid,
        },
    )
    if invalid:
        raise ValueError(f"Unexpected tasks within profiling windows: {invalid}")


def _samples(folder, manifest):
    warm, count, rounds = (manifest[k] for k in ("warmup", "iterations", "rounds"))
    cases = manifest["cases"]
    targets = {k for c in cases for k in c["kernels"]}
    # Host and device timestamps can straddle a marker even after synchronize().
    # Keep device order and durations, using host IDs only for window membership.
    launches = _host_launch_times(folder / "profiles", manifest["impl"])
    tasks, all_tasks = _read_tasks(folder / "profiles", targets, launches)
    _check_windows(folder, manifest, all_tasks)
    total = (warm + count) * rounds * sum(len(c["kernels"]) for c in cases)
    if len(tasks) != total:
        raise ValueError(f"expected {total} matching kernel tasks, found {len(tasks)}")
    queue = iter(tasks)
    records = []
    for case in cases:
        kernels = case["kernels"]
        per_stage = [[] for k in kernels]
        samples = []
        for r, marker in enumerate(case["markers"], 1):
            for i in range(1 - warm, count + 1):
                stages = []
                for name, bucket in zip(kernels, per_stage, strict=True):
                    start, actual, row = next(queue)
                    if actual != name:
                        raise ValueError(
                            f"{case['case']} at {start} expected {name}, found {actual}"
                        )
                    measured = marker["start_ns"] <= row["_launch_ns"] < marker["end_ns"]
                    if measured != (i > 0):
                        raise ValueError(f"Task at {start} misaligned with {marker['tag']}")
                    if measured:
                        data = _stage(row)
                        stages.append(data)
                        bucket.append(data)
                if i > 0:
                    samples.append({"round": r, "iteration": i, **_complete(stages)})
        records.append(
            {
                "case": case["case"],
                "input_sha256": case["input_sha256"],
                "samples": samples,
                "stages": [_summary(k, rows) for k, rows in zip(kernels, per_stage, strict=True)],
            }
        )
    return records


def _write_profile_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def _summarize_profile(row, rounds, iterations):
    samples = row["samples"]
    expected = {(r, i) for r in range(1, rounds + 1) for i in range(1, iterations + 1)}
    if len(samples) != len(expected) or {(s["round"], s["iteration"]) for s in samples} != expected:
        raise ValueError("Incomplete or duplicated round samples")
    case = BY_NAME[row["case"]]
    s = {
        "case": case.name,
        "batch": case.batch,
        "seqlen": case.seqlen,
        "tokens": case.tokens,
        "input_sha256": row["input_sha256"],
        "count": len(samples),
    }
    for k in ("us", "mte2"):
        values = [e.get(k) for e in samples]
        if any(v is None or not math.isfinite(v) for v in values):
            raise ValueError(f"{k} missing or not finite")
        s[k] = median(values)
    return s


def parse_profile(folder):
    """Validate each profiling window and report full-call medians per case."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    impl = manifest["impl"]
    if (
        not manifest["complete"]
        or impl not in ("cce", "tilelang")
        or any(manifest[k] != v for k, v in PERF_RUN.items())
        or [r["case"] for r in manifest["cases"]] != [c.name for c in CASES]
    ):
        raise ValueError("Incomplete or unexpected profiling run")
    refs = _verified_inputs(folder, manifest.get("model_perf", False))
    for case, row in zip(CASES, manifest["cases"], strict=True):
        expected = (
            cce_schedule(case.tokens, manifest["cube_cores"])["kernels"]
            if impl == "cce"
            else _tilelang_kernels(case)
        )
        if row["input_sha256"] != refs[case.name] or row["kernels"] != expected:
            raise ValueError(f"Unexpected input or kernel schedule for {case.name}")
    _export_if_missing(folder / "profiles", folder)
    samples = _samples(folder, manifest)
    rows = [_summarize_profile(s, manifest["rounds"], manifest["iterations"]) for s in samples]
    save(folder / "samples.json", samples)
    _write_profile_csv(folder / "summary.csv", rows)
    return rows


# Host-side orchestration. Only accuracy may run on a shared card.
def choose_device(requested, wait, exclusive):
    deadline = time.monotonic() + wait
    while True:
        cards = snapshot()
        if requested is not None and requested not in cards:
            raise ValueError(f"Unknown 950DT physical device {requested}")
        allowed = [requested] if requested is not None else sorted(cards)
        idle = [i for i in allowed if is_idle(cards[i])]
        if idle:
            time.sleep(2)
            again = snapshot()
            for i in idle:
                if i in again and is_idle(again[i]):
                    return i
        if not exclusive:
            # The largest PyTorch Golden needs more scratch space than the operator.
            free = {
                i: cards[i]["capacity"] - cards[i]["used"] for i in allowed if cards[i]["healthy"]
            }
            if free and max(free.values()) >= 14500:
                return max(free, key=free.get)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        print(time.strftime("%F %T"), "Waiting for an eligible 950DT", flush=True)
        time.sleep(min(60, remaining))


def monitored(cmd, folder, card, exclusive):
    if exclusive and not is_idle(snapshot()[card]):
        raise RuntimeError("Device occupied before capture")
    log = folder / "run.log"
    print("Running", folder, flush=True)
    with (
        log.open("w") as output,
        (folder / "devices.jsonl").open("w") as stats,
        subprocess.Popen(
            cmd, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    state = snapshot()[card]
                    print(json.dumps(dict(ts=time.time(), **state)), file=stats, flush=True)
                    if not state["healthy"]:
                        raise RuntimeError("Device is unhealthy")
                    if not exclusive:
                        continue
                    manifest = folder / "manifest.json"
                    worker = json.loads(manifest.read_text())["pid"] if manifest.exists() else None
                    for pid in state["pids"]:
                        try:
                            if pid != worker and os.getpgid(pid) != proc.pid:
                                raise RuntimeError(
                                    "Another process used the card. Discard this run."
                                )
                        except ProcessLookupError:
                            continue
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    if proc.returncode:
        raise RuntimeError(f"Worker failed, see {log}\n{log.read_text(errors='replace')[-1800:]}")
    if exclusive and not is_idle(snapshot()[card]):
        raise RuntimeError("Card no longer isolated at end of capture")


def run_benchmark(args, device, worker):
    results = {}
    for impl in ["cce", "tilelang"] if args.with_cce else ["tilelang"]:
        folder = args.out / impl
        (folder / "profiles").mkdir(parents=True)
        command = [
            "msprof",
            f"--output={folder / 'profiles'}",
            "--type=text",
            "--ai-core=on",
            "--task-time=on",
            "--aic-mode=task-based",
            "--aic-metrics=PipeUtilization",
            "--msproftx=on",
            "--runtime-api=on",
            *worker,
            "--worker",
            impl,
            "--out",
            str(folder),
        ]
        monitored(command, folder, device, True)
        meta = json.loads((folder / "manifest.json").read_text())
        if (
            meta["impl"] != impl
            or meta["physical_device"] != device
            or meta["standalone_sha256"] != need_sha()
            or meta["model_perf"] != args.model_perf
        ):
            raise ValueError("Profile device or source mismatch")
        results[impl] = parse_profile(folder)
        for row in results[impl]:
            print(
                impl,
                row["case"],
                f"{row['us']:.4f} us",
                f"AIV MTE2 {row['mte2']:.2%}",
            )
    if not args.with_cce:
        return 0
    accuracy = json.loads((args.out / "accuracy.json").read_text())
    passed_cases = {r["case"]: r["passed"] for r in accuracy["cases"]}
    comparison = []
    for ref, tl in zip(results["cce"], results["tilelang"], strict=True):
        if ref["case"] != tl["case"] or ref["input_sha256"] != tl["input_sha256"]:
            raise ValueError("Unmatched inputs")
        comparison.append(
            {
                "case": tl["case"],
                "phase": tl["case"].split("_")[0],
                "batch": tl["batch"],
                "seqlen": tl["seqlen"],
                "tokens": tl["tokens"],
                "cce_us": ref["us"],
                "tilelang_us": tl["us"],
                "speedup": ref["us"] / tl["us"],
                "cce_mte2": ref["mte2"],
                "tilelang_mte2": tl["mte2"],
                "accuracy_passed": passed_cases[tl["case"]],
                "passed": tl["us"] < ref["us"],
            }
        )
    _write_profile_csv(args.out / "comparison.csv", comparison)
    passed = sum(x["passed"] for x in comparison)
    print(f"TileLang faster on {passed}/{len(CASES)} shapes")
    return int(passed != len(CASES))


def main():
    global CASES, GENERAL_CASES, BY_NAME
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cpu", action="store_true", help="CPU Golden smoke test only")
    parser.add_argument("--general", action="store_true", help="also run dynamic T/H and API checks")
    parser.add_argument("--tails", action="store_true", help="include six wave-boundary cases in accuracy and profiling")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--perf", action="store_true", help="profile all six outputs after accuracy")
    mode.add_argument("--model-perf", action="store_true", help="profile the GLM entry with four valid outputs")
    parser.add_argument("--device", type=int, help="physical device index, default automatic")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for a suitable card")
    parser.add_argument(
        "--with-cce", action="store_true", help="also run the corrected CCE operator"
    )
    parser.add_argument(
        "--cce-lib", type=Path, help="use this corrected CCE library, implies --with-cce"
    )
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--worker", choices=["accuracy", "cce", "tilelang"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.perf = args.perf or args.model_perf
    if args.tails:
        extra = tuple(Case(1, t) for t in (511, 512, 513, 1025, 4097, 16385))
        CASES = RELEASE_CASES + extra
        BY_NAME = {c.name: c for c in CASES}
        GENERAL_CASES = tuple(c for c in GENERAL_CASES if c not in extra)
    if args.worker:
        if args.worker == "accuracy":
            return run_accuracy(args)
        args.impl = args.worker
        perf_worker(args)
        return 0
    args.with_cce = args.with_cce or args.cce_lib is not None
    if args.cpu and (args.perf or args.with_cce or args.general or args.tails):
        parser.error("--cpu is a Golden-only check")
    if args.wait < 0:
        parser.error("--wait must be nonnegative")
    if args.perf and not shutil.which("msprof"):
        parser.error("msprof unavailable. Source the CANN environment first.")
    run_id = time.strftime("need_%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    args.out = (args.out or Path("t") / run_id).resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    print("Output", args.out, flush=True)
    if args.cpu:
        return run_accuracy(args)
    metadata = {
        "standalone_sha256": need_sha(),
        "test_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
    }
    if args.with_cce:
        library = args.cce_lib.resolve(strict=True) if args.cce_lib else build_reference(args.out)
        os.environ["SGLANG_GLM_MHC_FULL_SO"] = str(library)
        metadata["cce_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    device = choose_device(args.device, args.wait, args.perf)
    if device is None:
        print("No suitable 950DT. No device measurements collected.", file=sys.stderr)
        return 75
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    print("Physical device", device, flush=True)
    save(args.out / "run.json", dict(physical_device=device, **metadata))
    worker = [sys.executable, "-B", "-u", str(SCRIPT)]
    if args.tails:
        worker.append("--tails")
    if args.model_perf:
        worker.append("--model-perf")
    acc = [*worker, "--worker", "accuracy", "--out", str(args.out)]
    if args.with_cce:
        acc.append("--with-cce")
    if args.general:
        acc.append("--general")
    monitored(acc, args.out, device, args.perf)
    result = json.loads((args.out / "accuracy.json").read_text())
    if (
        not result["completed"]
        or not result["passed"]
        or len(result["cases"]) != len(CASES)
        or len(result["edges"]) != len(CASES[:2]) * len(EDGES)
        or (args.general and len(result["general"]) != len(GENERAL_CASES))
        or (args.general and not result["api_checks"])
        or result["standalone_sha256"] != metadata["standalone_sha256"]
        or result["visible_devices"] != str(device)
    ):
        raise ValueError("Missing or mismatched accuracy results")
    print(f"Accuracy passed on {len(CASES)} shapes and {len(result['edges'])} edge cases", flush=True)
    model_cases = [r for r in result["cases"] if "model_inputs" in r]
    if not {c.name for c in RELEASE_CASES}.issubset({r["case"] for r in model_cases}):
        raise ValueError("GLM validation did not cover the release cases")
    print(f"GLM passed on {len(model_cases)} shapes with four bitwise matches each", flush=True)
    if args.general:
        print(f"Also passed {len(result['general'])} extra shapes and {len(result['api_checks'])} API checks", flush=True)
    return run_benchmark(args, device, worker) if args.perf else 0


if __name__ == "__main__":
    raise SystemExit(main())
