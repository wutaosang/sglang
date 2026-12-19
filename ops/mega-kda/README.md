# MegaKDA-CCE (`v6.5-RC4`: `T022` `TP8 n12_mg` Entry Flattening + `T020 T1_rot` `wave16` Head Rotation)

> **目录说明（本仓库 `ops/mega-kda`）**
>
> 本目录是 MegaKDA-CCE **`v6.5-RC4` 发布包的纯源码 + 文档版本**，提取自
> `sgl-kernel-npu-mega-kda-v6.5-RC4-ascend950-20261218.tar.gz`
> （SHA-256 `c077f38442e9772c6e86dd811419acf42029929160591c01d1c7972d019c639e`；
> 上游 `feat/v6.5 @ 4a4be4794a3b38a706ba6709a5c2db92c02d71b6`，tag `v6.5-RC4`，发布日期 2026-12-18）。
> 除下表所列内容外，所有文件均与原始发布包**逐字节一致**；下文正文为原始发布包 README，其"Directory Layout"仍按原始包布局描述。
>
> | 未纳入本目录的内容 | 原因 |
> | :--- | :--- |
> | `cann9.2+-torch2.13/libmega_kda_cce.so`、`cann9.2+-torch2.13/build_info.json` | 预编译二进制（23.7 MB）及其构建元数据；仓库 `.gitignore` 忽略 `*.so` |
> | `cann9.2+-torch2.13/mega_kda_cce.py`、`mega_recurrent_kda.py` | 与 `source/python/sgl_kernel_npu/operators/attention/kda/` 下文件逐字节相同 |
> | `v63_roofline_dashboard.html`、`v65_rc4_roofline_dashboard.html` | 生成的 HTML 性能看板（两份内容相同），非源码 |
> | `SHA256SUMS.txt` | 针对完整发布包（含 `.so`）的校验清单，剔除二进制后已不适用；原始 tar 包校验和见上 |
> | `source/benchmarks/*.csv` | 基准测试结果数据，仓库 `.gitignore` 忽略 `*.csv`（同名 `.py` 基准脚本已保留） |
> | `source/csrc/mega_kda_cube.h`、`mega_kda_kernel.h`、`mega_kda_vec.h` | 与 `source/csrc/cce/mega_kda/op_kernel/` 下文件逐字节相同；`build_from_source.sh` 与 `CMakeLists.txt` 均未引用 |
> | `source/docs/` 下与顶层重复的 5 个文档 | 逐字节相同，统一保留顶层副本（`source/docs/` 仅保留其独有的 `V62_HARDWARE_BUGS_AND_LESSONS.md` 与 `api/`） |
> | 顶层 `examples/`、`tests/` | 与 `source/examples/`、`source/tests/python/operators/attention/kda/` 下文件逐字节相同 |
>
> **获取 `.so`**：从原始发布包解出 `cann9.2+-torch2.13/` 后执行 `bash install_into_sglang.sh`；或在 CANN 9.2 / 9.3 + PyTorch 2.13 环境中 `bash build_from_source.sh` 自行编译（输出目录含 `.so` 与两个 `.py`）。
> **验证**：`python3 source/tests/python/operators/attention/kda/verify_dropin.py --dir <含 libmega_kda_cce.so 的目录>`。

Ultra-fast, ultra-low-memory native Ascend C / CCE (`dav-3510`, 1C:2V) implementation of `mega_recurrent_kda` & `commit_kda_replayssm` for **Kimi Delta Attention (KDA) Decode & MTP Speculative Verification** on Ascend 950DT, supporting **BF16 (W16A16)**, **MXFP8 (W8A8, `F8_E4M3` + OCP `E8M0` block-32 scale, ND & `FRACTAL_NZ`)**, and **wide `{FP32, BF16, FP16}` decoupled Mamba state**.

## Documentation, Interface Spec & Roofline Dashboard Index

| File | Description |
| :--- | :--- |
| [MegaKDA_Operator_Interface_Spec.xlsx](MegaKDA_Operator_Interface_Spec.xlsx) | **Official 2-Sheet Operator Interface Specification** (`构建入口` & `运行入口`: build entrypoints, runtime signatures, wide `{FP32, BF16, FP16}` state dtypes, `TP8 N=12`, `2D+query_start_loc`, Pre-Quant MXFP8 `fused_lr`, ReplaySSM & Scheme B constraints, `B=41..64` workspace contract) |
| [v65_rc4_roofline_dashboard.html](v65_rc4_roofline_dashboard.html) | **Interactive Unified Hardware Roofline Dashboard** covering `v6.5-RC4 @ 4a4be47` (`N=96` + `TP8 N=12` + Cold-HBM, `sha12=95258ed15339`, also copied as [v63_roofline_dashboard.html](v63_roofline_dashboard.html)) |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | Full `v6.5-RC4` release notes, 18-TU SASS/ELF/VLOOP audit (`0` spills, `31/31` `c2_ch0` `VLOOP mod8==0`, AIC I-cache miss `1.3% -> 0.1-0.2%`), `185/185` Golden gate, and `NPU 2 324 ticks CLEAN` paired ABBA benchmarks vs `v6.5-RC3` |
| [MANIFEST.json](MANIFEST.json) | Machine-readable release manifest (commit SHA `4a4be4794a3b38a706ba6709a5c2db92c02d71b6`, tag `v6.5-RC4`, binary SHA256 `81fdb6b456a477b087e7beabeba8c952a6c3509ae496babef2fb9d7afc2bc112`, 18-TU SASS audit, Gate 1/2/3 verification results) |
| [DESIGN.md](DESIGN.md) | Ascend 950DT 1C:2V heterogeneous micro-architecture & memory plan design document |
| [SGLANG_REPLAYSSM_INTEGRATION.md](SGLANG_REPLAYSSM_INTEGRATION.md) | SGLang ReplaySSM & Scheme B Dual-Pool zero-copy integration guide |
| [SGLANG_REPLAYSSM_STATE_POOL_AUDIT.md](SGLANG_REPLAYSSM_STATE_POOL_AUDIT.md) | SGLang ReplaySSM state-pool self-audit & troubleshooting checklist |

## What's New in `v6.5-RC4` (`feat/v6.5 @ 4a4be47`, tag `v6.5-RC4`) vs `v6.5-RC3 (76bb4d9)`

1. **`T022` (`ffcdeb7`, strictly `TU_ROLE==2 && DM_SCOPE==3`)**: Flattens the `TP8 n12_mg` common entry prologue & dispatch path (eliminating `is_dense_uniform_2d_slow` 96-core full-table scan, nested `noinline` layers, and redundant 512 B `make_gp` stack copies) and adds `c2_ch0` `snop` alignment locking **31/31 VLOOP `mod8==0`**, dropping AIC I-cache miss from `1.3%` to **`0.1–0.2%`**.
2. **`T020 T1_rot` (`4a4be47`, strictly `TU_ROLE==1 && GATE_MODE==2`, `+24/-1` lines)**: Introduces `B=16 S=6 N=96 BF16-state SchB` `wave16` head rotation balancing + `aiv_tu1_deinterleave_conv_w_f32_cold` `nop` alignment with zero ReplaySSM overhead (**16/18 `.o` TUs** bit-identical vs `ffcdeb7`, **14/18 `.o` TUs** bit-identical vs `v6.5-RC3`).

### Verification Summary (`Gate 1 / 2 / 3` All PASS)

- **Gate 1 PASS (ELF / SASS / VLOOP)**:
  - 18-TU build (`23,676,296 B`, `SONAME=libmega_kda_cce.so`, `has_rpath=False`, `0 libtorch_python`, `ABI LOAD: OK`), **`0 v_spills`**, **`0 s95_spills`**, `31/31` `n12_mg` `c2_ch0` `VLOOP mod8==0`, `16/18` `.o` TUs bit-identical vs `ffcdeb7` (`14/18` vs `v6.5-RC3`).
- **Gate 2 PASS (`185/185` Golden)**:
  - `47/47 golden_t013.py` (incl. `DET-50x` + `NPUGraph` hot-switch `0.000e+00` / `0.0000 MB` leak) + `78/78 verify_fp16_state_t009.py` + `60/60 verify_t020_schb` (`0.000e+00` bitwise match).
- **Gate 3 PASS (`NPU 2 324 ticks CLEAN`, `0 overlaps`, paired ABBA vs `v6.5-RC3`)**:
  - **Cold-HBM `TP8 B=128`**: **8/8 all-new WRs** (`-29.99 us` paired / `1248.66 us` sum): NZ `138.08 / 159.40 / 155.59 / 165.69`, ND `139.22 / 163.18 / 160.01 / 167.49`.
  - **Cold-HBM `B=16`**: `-5.04 us` paired across 12 cells (20/20 Cold-HBM within `<=0.39 us` of WR): ND SchB **`236.20`** (`-2.39`, WR), NZ SchB **`230.97`** (`-1.41`, WR), 10 ReplaySSM cells zero regression.
  - **Warm-L2 `N=96 B=16`**: NZ SchB `207.48` (`-1.42`), ND SchB `222.67` (`-1.20`), ReplaySSM zero regression (`34-cell` mean `169.33 us`, `87.32%` RF).
  - **Warm-L2 `TP8 B=128`**: **8/8 sweep** (`-22.62 us`): NZ `127.78 / 139.42 / 138.20 / 147.53` (`4/4` WR), ND `129.18 / 146.89 / 140.19 / 149.60` (`a6` new WR).
  - **Warm-L2 `TP8 B=256 S=6`**: **10/10 sweep & all-new WRs** (`-85.53 us`): ND `238.91 / 279.74 / 269.64 / 284.05 / 361.42`, NZ `240.68 / 281.22 / 269.78 / 283.13 / 356.77`.

## Directory Layout

- `MegaKDA_Operator_Interface_Spec.xlsx` — Official 2-sheet Excel operator interface specification (`构建入口` & `运行入口`).
- `v65_rc4_roofline_dashboard.html` & `v63_roofline_dashboard.html` — Interactive Unified Hardware Roofline Dashboard (`v6.5-RC4 @ 4a4be47`, `sha12=95258ed15339`).
- `cann9.2+-torch2.13/` — Single prebuilt 18-TU cross-CANN (`9.2.0` & `9.3.0`) `libmega_kda_cce.so` binary (`23,676,296 B`, `sha256=81fdb6b456a477b087e7beabeba8c952a6c3509ae496babef2fb9d7afc2bc112`, `18/18 V_spills = 0`, `RPATH = NONE`, `0 libtorch_python`), `build_info.json`, and Python adapters (`mega_kda_cce.py`, `mega_recurrent_kda.py`).
- `MANIFEST.json` — Machine-readable release manifest.
- `build_from_source.sh` — Standalone 18-TU source rebuild script (`CCE_MEGA_KDA_DM_SCOPE`) with automated SASS spill & ABI load audit.
- `install_into_sglang.sh` — Drop-in installer into `sgl-kernel-npu` / SGLang defaulting directly to `cann9.2+-torch2.13/` across CANN 9.2 & 9.3 containers.
- `SHA256SUMS.txt` — Full package SHA-256 verification manifest.
- `README.md`, `RELEASE_NOTES.md`, `DESIGN.md`, `SGLANG_REPLAYSSM_INTEGRATION.md`, `SGLANG_REPLAYSSM_STATE_POOL_AUDIT.md` — Release, architecture, integration, and audit documentation.
- `source/` — Complete `sgl-kernel-npu` operator source tree (`csrc/`, `csrc/cce/mega_kda/`, `python/`, `benchmarks/`, `docs/`, `examples/`, `tests/`).
- `examples/` & `tests/` — Standalone runnable ReplaySSM example and verification test suites.

## Quick Install & Verify

```bash
# Install into active SGLang / sgl_kernel_npu environment (CANN 9.2 or CANN 9.3, PyTorch 2.13)
bash install_into_sglang.sh

# Or rebuild from source for a custom CANN / PyTorch environment
source /usr/local/Ascend/cann/set_env.sh
bash build_from_source.sh --out-dir ./custom_out --jobs 8 --env-tag custom
```
