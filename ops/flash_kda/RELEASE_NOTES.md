# FlashKDA CCE v19.5 Release Notes (Ascend 950 / dav-3510)

- **Release Date**: 2026-12-11
- **Upstream Base**: `sgl-kernel-npu` `feat/cce-flash-kda` (`1d854cf2712c777703817e733dc17bba9e5c1c62`, local branch `cce-flash-kda-v19` = `7a8175e`, separated from `cce-flash-kda-v18` = `2f92f3d`)
- **Target Hardware**: Huawei Ascend 950 (`dav-3510`, ARCH35, 28/32 AI Cores)

---

## 1. What's New in v19.5 (0-ULP Microarchitectural Pipeline Overlap & Standalone Fixed/Varlen Recurrent Fast Path)

### 1.1 Kernel Performance & Architecture Upgrades
1. **Decoupled `A_kk`-First Gram + `AIC_AQK_UB_READY` Early Release (`memory_plan.h`, `kda_v3_common.h`)**:
   - Split Gram AIC scheduling (`fire_gram_mmad_one` + `aic_run_gram_and_emit_ub`) to emit `A_kk` MMAD & FixPipe FIRST and signal `AIC_GRAM_READY` immediately, waking AIV `inv16` while overlapping `Q_main / Q_bl` L1→L0A loads with `A_kk` MMAD and hiding `PIPE_FIX→PIPE_M` behind `A_qk` MMAD before signaling `AIC_AQK_UB_READY`.
2. **Zero-Bubble Fused WY Wave 2 → `(-W)@S_T` (`kda_v3_common.h`)**:
   - Reordered WY Wave 2 in `aic_wy_and_recurrence_chunk` to compute `-W` first and stream `-W → L1` via strictly 1:1 `(M, N)` `asc_unit_flag_mode::ENABLE_UPDATE` concurrently with `U_pre` MMAD, overlapping `S_T → l0b0` and `-W → free l0a0` loads, and streaming `V_new → L1` via `ENABLE_UPDATE` concurrently with `K_res^T → free l0a1` preload.
3. **`ΔS`-First Recurrence Wave 2 & Split Stage 1 `ToGM` FixPipe Overlap (`kda_v3_common.h`, `split_kda_kernel.h`)**:
   - Stream `ΔS → UB` + `AIC_DST_READY` first so AIV state carry/update runs in parallel with `O += A_qk @ V_new` MMAD on both Fused and Split Stage 2 paths; Split Stage 1 `ToGM` overlaps `ws_u_init_gm` FixPipe with `l0c_negw` MMAD and `ENABLE_UPDATE` on `ws_negw_gm`.
4. **Fine-Grained `emit_h_pending` Barrier (`fused_kda_kernel.h`)**:
   - Replaced unconditional `ev3` wait in `OutputH=true` before `inv16` with `emit_h_pending`, waiting only when the prior chunk actually emitted `output_h` or `track_state` — eliminating Scheme B (`track_state`) stall overhead across the 99% non-emitting chunks.
5. **Standalone 19th Translation Unit `flash_kda_recurrent.cce` — Unified Fixed & Varlen `T <= 4` Recurrent Fast Path (`recurrent_kda_kernel.h`, `flash_kda_recurrent.cce`, `fwd_launch.h`, `flash_kda_dispatch.cpp`, `CMakeLists.txt`)**:
   - Extracted `recurrent_kda_aiv_kernel<bool StateFP32>` out of the 6 Fixed `.o` variants into a dedicated 4,068 B `cce_flash_kda-recurrent.o` object, eliminating Split Stage 1 device ELF alignment perturbation and shrinking `.so` size by 30–80 KB across all 3 toolchains.
   - Extended the AIV-only FP32 Recurrent fast path to **Varlen (`T_total <= 4`)** with full support for `OutputH`, `track_state` (`track_c == 0 / 1`), empty sequences, paged pools, and `-1` padded slots — delivering **2.5×–3.4×** speedup on TP8 `H12_Var_N1_T1` and **2.87×** pure-kernel speedup on `H96_N1_T1_Dummy` with higher FP32 accuracy.
6. **Inherited `v19.1`–`v19.4` Capabilities**:
   - Includes 2D Strided Beta DMA (`H > 32`), single-sequence Varlen Preemptive/Hybrid Tail, Bulk+LPT scheduler, cross-device `DeviceGuard`, `importlib.util.find_spec` installer hardening, Scheme A (`output_h=True`), Scheme B (`track_state + track_chunk_idx`), and all 12 audit fixes (`NEW-1` ~ `NEW-12`).

---

## 2. Full 57-Object SASS Audit (3 Environments × 19 Units)

Audited with CANN `msobjdump` / `llvm-objdump` across all 57 objects (`3 envs × (18 Fused/Split + 1 Recurrent)`):

| Target Env | CANN / BiSheng | PyTorch / `torch_npu` | Units | `TOTAL_S95` | `MAX_AIV` (Budget 16,384 B) | `fixed_h` AIV | `recurrent.o` | `.so` Size |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cann9.2.0` | `9.2.0 B237` (2026-10-15) | `2.13.0` / `2.13.0` | 19 | **0** | **15,652 B** (`+732 B`) | 14,100 B (`+2,284 B`) | 4,068 B | 8.27 MiB |
| `cann9.3.0` | `9.3.0-beta.1 B008` (2026-10-20) | `2.13.0` / `2.13.0` | 19 | **0** | **15,652 B** (`+732 B`) | 14,100 B (`+2,284 B`) | 4,068 B | 8.13 MiB |
| `cann9.3.0-torch2.10` | `9.3.0 B060` (2026-11-10) | `2.10.0` / `2.10.0.post7` | 19 | **0** | **15,652 B** (`+732 B`) | 14,100 B (`+2,284 B`) | 4,068 B | 8.17 MiB |

---

## 3. Hardware Verification Summary (Ascend 950)

All 3 packaged environments and 4-card HCCL multi-rank workloads verified on real Ascend 950DT hardware:
- **CANN 9.2.0 (`sglang:cann9.2.0-950-B050`, NPU 0)**:
  - Standalone `verify_dropin.py --dir cann9.2.0`: **15/15 PASS** (incl. Case 14 NO-TP `H=96/33` & Case 15 Varlen Recurrent `T<=4`).
  - `install_into_sglang.sh` + `verify_dropin.py --installed`: **15/15 PASS**.
  - Upstream `pytest -v -k cce test_chunk_kda_fwd.py`: **28/28 PASSED** in 12.33s (added `test_cce_varlen_recurrent_fast_path`).
  - `install_into_sglang.sh --uninstall`: cleanly restored original `chunk_kda_fwd.py`.
- **CANN 9.3.0 (`sglang:cann9.3.0-950-test-arm64`, NPU 0)**:
  - Standalone `verify_dropin.py --dir cann9.3.0`: **15/15 PASS**.
- **CANN 9.3.0 + Torch 2.10 (`fooling_kda_cann93`, NPU 0)**:
  - Standalone `verify_dropin.py --dir cann9.3.0-torch2.10`: **15/15 PASS**.
- **4-Card HCCL + DP64/EP64 Asymmetric `H=96` Stress (`sglang:cann9.2.0-950-B050`, NPUs 0–3)**:
  - Interleaved `all_to_all_single` + separate-stream `all_reduce` across asymmetric `T=1` Varlen Recurrent, `T=4096` Preemptive, empty/`-1`/DP-padded workloads, plus cross-device `DeviceGuard` under BOTH `TASK_QUEUE_ENABLE=2` (Eager) and `TASK_QUEUE_ENABLE=1` (NPUGraph): **100% PASS (4/4 ranks)**.

---

## 4. Performance on Ascend 950DT (28 AI Cores): TP8 (`H=12`) & NO-TP (`H=96`)

Measured on `fooling_kda_cann93` (CANN 9.3.0 B060, idle NPU 0, `D=128`).

### 4.1 TP8 (`H=12`) 16-Scene Direct ABA Comparison (`v19.4_a / v19.5 / v19.4_b`, batched NPUGraph pure kernel for `T < 100K`, Eager for `150K / 1M`)

| TP8 Scene (`H=12`) | Path | `v19.4` Base (`a/b`, us) | **v19.5 Base (us)** | Base Gain | `v19.4` Track (`a/b`, us) | **v19.5 Track (us)** | Track Gain |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| `H12_Dec_B1_T1` (Fixed) | Recurrent | 4.3 / 8.7 | **4.2** | +2.7% (avg 1.56×) | 4.3 / 8.7 | **4.2** | +2.7% (low jitter) |
| `H12_Dec_B8_T1` (Fixed) | Recurrent | 26.9 / 15.6 | **11.2** | **1.39×–1.90×** | 26.9 / 15.6 | **11.2** | **1.39×–1.90×** |
| `H12_MTP_B4_T4` (Fixed) | Recurrent | 14.5 / 18.7 | **14.4** | +0.6% (low jitter) | 14.5 / 18.7 | **14.4** | +0.6% |
| `H12_Var_N1_T1` (Varlen) | **Varlen Rec** | 11.6 / 18.2 | **4.4** | **2.66×–3.41×** | 11.6 / 18.0 | **4.7** | **2.49×–3.19×** |
| `H12_B1_T512` | Split | 33.5 / 37.3 | **32.3** | **+3.9%–+9.8%** | 33.3 / 37.0 | **32.2** | **+3.4%–+9.3%** |
| `H12_B1_T1024` | Split | 52.4 / 54.7 | **51.1** | **+2.7%–+5.0%** | 52.2 / 53.7 | **51.4** | **+1.5%–+3.0%** |
| `H12_B1_T4096` | Split | 171.7 / 171.9 | **163.5** | **+5.1%** | 171.8 / 171.7 | **163.0** | **+5.4%** |
| `H12_B1_T8192` | Split | 328.9 / 327.0 | **313.0** | **+4.8%** | 328.2 / 326.0 | **312.1** | **+4.8%** |
| `H12_B1_T16384` | Split | 654.9 / 648.5 | **621.4** | **+4.9%** | 653.1 / 649.5 | **622.0** | **+4.7%** |
| `H12_B4_T4096` | Fused | 400.1 / 401.4 | **382.3** | **+4.8%** | 400.5 / 400.5 | **385.1** | **+4.0%** |
| `H12_CP_Small` `[512..64]` | Fused | 38.8 / 38.9 | **37.8** | **+2.8%** | 39.6 / 39.7 | **39.3** | **+0.9%** |
| `H12_CP_Med` `[2048..256]` | Fused | 110.6 / 110.8 | **105.1** | **+5.4%** | 111.3 / 111.3 | **106.2** | **+4.8%** |
| `H12_CP_DecPre` `[2048..1×5]` | Fused | 116.2 / 116.1 | **110.9** | **+4.7%** | 116.7 / 116.7 | **113.4** | **+2.9%** |
| `H12_CP_Mixed` `[4096..1]` | Fused | 213.3 / 215.9 | **201.9** | **+5.6%–+6.3%** | 213.7 / 216.6 | **203.3** | **+5.1%–+5.8%** |
| `H12_N1_150K` | Split (150K) | 5964.9 / 5947.1 | 5982.3 | flat (5.32× vs CB) | 5951.8 / 5947.7 | 5983.8 | flat (5.32× vs CB) |
| `H12_N1_1M` | Split (1M) | 41404 / 40690 | 41670 | flat (6.09× vs CB) | 41916 / 42122 | **41910** | +0.3% (6.09× vs CB) |

### 4.2 NO-TP (`H=96`) 14-Scene & Other Heads (`H=48/64/128`) vs `v19.4` & CANNBot 0.8.2

| Scene | `v19.4` Base | **v19.5 Base** | Base Gain | `v19.4` Track | **v19.5 Track** | Track Gain | v19.5 Base vs CB | v19.5 Track vs CB `+h` | Eager vs CB `+h` |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `H96_N1_T1_Dummy` | 48.6 us | **40.7 us** | **1.194×**\* | 51.1 us | **39.4 us** | **1.295×**\* | **1.12×** | **1.20×** | **39.05×** |
| `H96_N1_T64` | 44.6 us | **43.7 us** | +2.1% | 44.5 us | **33.8 us** | 1.317× | **1.06×** | **1.37×** | **37.49×** |
| `H96_N1_T512` | 117.9 us | **113.9 us** | **+3.5%** | 117.0 us | **113.5 us** | **+3.1%** | **1.03×** | **1.11×** | **19.66×** |
| `H96_N1_T2048` | 380.7 us | **367.5 us** | **+3.6%** | 380.2 us | **367.7 us** | **+3.4%** | **1.08×** | **1.16×** | **7.32×** |
| `H96_N1_T4096` | 718.9 us | **692.9 us** | **+3.7%** | 717.3 us | **693.4 us** | **+3.5%** | **1.12×** | **1.19×** | **5.00×** |
| `H96_N1_T8192` | 1,394.7 us | **1,344.4 us** | **+3.7%** | 1,391.2 us | **1,344.3 us** | **+3.5%** | **1.13×** | **1.21×** | **3.23×** |
| `H96_N1_T16384` | 2,738.4 us | **2,649.4 us** | **+3.4%** | 2,743.2 us | **2,661.2 us** | **+3.1%** | **1.16×** | **1.36×** | **2.33×** |
| `H96_N4_T512x4` | 405.8 us | **390.0 us** | **+4.1%** | 405.5 us | **390.1 us** | **+3.9%** | **1.02×** | **1.07×** | **8.37×** |
| `H96_VarMix6` | 433.9 us | **417.2 us** | **+4.0%** | 434.8 us | **419.6 us** | **+3.6%** | **1.02×** | **1.07×** | **7.54×** |
| `H96_CP_DecPre` | 782.4 us | **752.6 us** | **+4.0%** | 785.1 us | **757.0 us** | **+3.7%** | 0.99× | **1.04×** | **5.34×** |
| `H96_N4_T2048x4` | 1,414.9 us | **1,362.8 us** | **+3.8%** | 1,417.3 us | **1,365.0 us** | **+3.8%** | **1.04×** | **1.34×** | **3.37×** |
| `H96_N1_150K` | 30.84 ms | **29.78 ms** | **+3.5%** | 31.09 ms | **29.83 ms** | **+4.2%** | **1.90×** | **1.97×** | **1.97×** |
| `H96_N1_256K` | 52.99 ms | **50.35 ms** | **+5.2%** | 53.08 ms | **50.53 ms** | **+5.0%** | **1.91×** | CB `+h` OOM | CB `+h` OOM |
| `H96_N1_1M_shr` | 195.44 ms | **188.43 ms** | **+3.7%** | 195.25 ms | **189.44 ms** | **+3.1%** | **2.06×** | CB `+h` OOM | CB `+h` OOM |
| `H48_N1_T4096` | 432.9 us | **426.0 us** | **+1.6%** | 434.1 us | **428.7 us** | **+1.3%** | 0.95× | 0.98× | **6.97×** |
| `H64_N1_T4096` | 499.2 us | **482.2 us** | **+3.5%** | 498.9 us | **482.4 us** | **+3.4%** | **1.20×** | **1.29×** | **6.72×** |
| `H128_N1_T4096` | 985.4 us | **943.7 us** | **+4.4%** | 985.1 us | **943.8 us** | **+4.4%** | CB ERR | CB ERR | CB ERR |

> \* `H96_N1_T1_Dummy` batched pure-kernel latency dropped from `38.4 us` to **`13.4 us` (`2.87×`)**; single-shot NPUGraph above includes ~25 us fixed graph launch overhead.
