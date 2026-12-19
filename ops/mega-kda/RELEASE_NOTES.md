# MegaKDA-CCE v6.5-RC4 Release Notes (Ascend 950DT)

- **Release Date**: 2026-12-18
- **Git Branch / Tag / Commit**: `feat/v6.5` / `v6.5-RC4` / `4a4be47` (`4a4be4794a3b38a706ba6709a5c2db92c02d71b6`)
- **Lineage vs `v6.5-RC3 (76bb4d9)`**: `ffcdeb7` (`T022`) → `4a4be47` (`T020 T1_rot`) on top of 18-TU `v6.5-RC3`
- **Target Hardware**: Ascend 950DT (`dav-3510`, ARCH35, 32-AIC / 64-AIV, 160 MB L2)
- **Binary**: `cann9.2+-torch2.13/libmega_kda_cce.so` (`23,676,296 B`, `sha256=81fdb6b456a477b087e7beabeba8c952a6c3509ae496babef2fb9d7afc2bc112`)
  - `SONAME=libmega_kda_cce.so`, `has_rpath=False`, `has_libtorch_python=False`, `0 v_spills`, `0 s95_spills`, `0` new `getenv`, `ABI LOAD: OK`

---

## 1. What's New in `v6.5-RC4` (`4a4be47`) vs `v6.5-RC3` (`76bb4d9`)

1. **`T022` (`ffcdeb7`, strictly `TU_ROLE==2 && DM_SCOPE==3`)**: Flattens the `TP8 n12_mg` common entry prologue and dispatch path — eliminating `is_dense_uniform_2d_slow` 96-core full-table scanning, double-layer `noinline` calls, and redundant 512 B `make_gp` stack copies — and adds `c2_ch0` `snop` alignment locking **31/31 VLOOP `mod8==0`**, slashing AIC I-cache miss from `1.3%` down to **`0.1–0.2%`**.
2. **`T020 T1_rot` (`4a4be47`, strictly `TU_ROLE==1 && GATE_MODE==2`, `+24/-1` lines)**: Adds `B=16 S=6 N=96 BF16-state SchB` `wave16` head rotation balancing plus `aiv_tu1_deinterleave_conv_w_f32_cold` `nop` alignment with zero ReplaySSM regression (**16/18 `.o` TUs** bit-identical vs `ffcdeb7`, **14/18 `.o` TUs** bit-identical vs `v6.5-RC3`).

---

## 2. Verified Real-Silicon Performance (`Socket-0 NPU 2 324 ticks CLEAN`, `0 overlaps`, Paired ABBA vs `v6.5-RC3`)

### A. Cold-HBM `TP8 N=12 B=128 S=6` (`8/8` All-New WRs, `-29.99 us` Paired / `1248.66 us` Sum)

| Format | Mode | **`v6.5-RC4` (`4a4be47`)** | Status |
|---|---|---:|---|
| **NZ** | `ReplaySSM_a0` | **`138.08 us`** | **WR** |
| **NZ** | `ReplaySSM_a3` | **`159.40 us`** | **WR** |
| **NZ** | `ReplaySSM_a5` | **`155.59 us`** | **WR** |
| **NZ** | `ReplaySSM_a6` | **`165.69 us`** | **WR** |
| **ND** | `ReplaySSM_a0` | **`139.22 us`** | **WR** |
| **ND** | `ReplaySSM_a3` | **`163.18 us`** | **WR** |
| **ND** | `ReplaySSM_a5` | **`160.01 us`** | **WR** |
| **ND** | `ReplaySSM_a6` | **`167.49 us`** | **WR** |

### B. Cold-HBM `N=96 B=16 S=6` (`-5.04 us` Paired Across 12 Cells, `20/20` Cold-HBM Within `<=0.39 us` of WR)

| Format | Mode | **`v6.5-RC4` (`4a4be47`)** | Notes |
|---|---|---:|---|
| **ND** | `ReplaySSM_a0` | **`176.77 us`** | Zero regression |
| **ND** | `ReplaySSM_a2m` | **`194.08 us`** | Zero regression |
| **ND** | `ReplaySSM_a3` | **`199.83 us`** | Zero regression |
| **ND** | `ReplaySSM_a5` | **`200.12 us`** | Zero regression |
| **ND** | `ReplaySSM_a6` | **`201.12 us`** | Zero regression |
| **ND** | `SchB` | **`236.20 us`** | **`-2.39 us` vs `v6.5-RC3` (WR)** |
| **NZ** | `ReplaySSM_a0` | **`162.92 us`** | Zero regression |
| **NZ** | `ReplaySSM_a2m` | **`178.64 us`** | Zero regression |
| **NZ** | `ReplaySSM_a3` | **`181.31 us`** | Zero regression |
| **NZ** | `ReplaySSM_a5` | **`182.23 us`** | Zero regression |
| **NZ** | `ReplaySSM_a6` | **`183.43 us`** | Zero regression |
| **NZ** | `SchB` | **`230.97 us`** | **`-1.41 us` vs `v6.5-RC3` (WR)** |

### C. Warm-L2 `N=96 B=16`, `TP8 B=128`, `TP8 B=256 S=6`, & `N=96` 34-Cell

- **Warm-L2 `N=96 B=16`**:
  - **NZ `SchB`**: **`207.48 us`** (`-1.42 us`), **ND `SchB`**: **`222.67 us`** (`-1.20 us`), ReplaySSM zero regression (`a0/a3/a5/a6`: NZ `149.16 / 164.04 / 164.05 / 164.24`, ND `161.97 / 178.42 / 177.65 / 178.65`).
- **Warm-L2 `TP8 B=128`** (`8/8` sweep, `-22.62 us` vs `v6.5-RC3`):
  - **NZ** (`4/4` WR): `a0 127.78 us` / `a3 139.42 us` / `a5 138.20 us` / `a6 147.53 us`
  - **ND**: `a0 129.18 us` / `a3 146.89 us` / `a5 140.19 us` / `a6 149.60 us` (`a6` new WR)
- **Warm-L2 `TP8 B=256 S=6`** (`10/10` sweep & all-new WRs, `-85.53 us` vs `v6.5-RC3`):
  - **ND**: `a0 238.91 us` / `a3 279.74 us` / `a5 269.64 us` / `a6 284.05 us` / `SchB 361.42 us`
  - **NZ**: `a0 240.68 us` / `a3 281.22 us` / `a5 269.78 us` / `a6 283.13 us` / `SchB 356.77 us`
- **Warm-L2 `N=96` 34-Cell (`source/benchmarks/v65_rc4_baseline_32aic_fused_lr.csv`)**: `169.33 us` mean (`87.32%` RF).

---

## 3. Verification Gates

- **Gate 1 (ELF / SASS / VLOOP)**: **PASS** — 18-TU build (`SONAME=libmega_kda_cce.so`, `has_rpath=False`, `0 libtorch_python`, `ABI LOAD: OK`), `0 v_spills`, `0 s95_spills`, `31/31` `n12_mg` `c2_ch0` `VLOOP mod8==0` (AIC I-cache miss `1.3% -> 0.1-0.2%`), `16/18` `.o` bit-identical vs `ffcdeb7` (`14/18` vs `v6.5-RC3`).
- **Gate 2 (Precision / Determinism / NPUGraph)**: **185/185 PASS** — `47/47 golden_t013.py` (incl. `DET-50x` + `NPUGraph` hot-switch `0.000e+00` / `0.0000 MB` leak) + `78/78 verify_fp16_state_t009.py` (wide `{FP32, BF16, FP16}` Mamba state) + `60/60 verify_t020_schb` (`0.000e+00` bitwise match).
- **Gate 3 (Zero-Overlap Performance)**: **PASS (`Socket-0 NPU 2 324 ticks CLEAN`, `0 overlaps`, paired ABBA vs `v6.5-RC3`)** across `Cold-HBM TP8 B=128`, `Cold-HBM B=16`, `Warm-L2 B=16`, `Warm-L2 TP8 B=128`, `Warm-L2 TP8 B=256`, and `Warm-L2 N=96`.
- **Interactive Dashboard**: Open `v65_rc4_roofline_dashboard.html` (also copied as `v63_roofline_dashboard.html`, `sha12=95258ed15339`, `JS node --check: PASS`) for the Roofline + Cold-HBM + 5-Pipe PMU explorer.
