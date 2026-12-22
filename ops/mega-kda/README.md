# MegaKDA-CCE v6.6-RC13-S4D · Ascend 950DT

Integration candidate built from `d8a736e9383828c6915cd21895621ef3d7220eb0` on 2026-12-21. The package identifier refers to this snapshot, not a Git tag. External interface remains compatible with v6.6-RC12.

## Verification available at packaging

The S=8 TP8 specialization passed 144/144 independent FP32 comparisons and 2/2 DET-20x checks. Its 20/20 cold-cache ABBA cases beat S4B. Full release regression is pending.

Prebuilt library targets Linux aarch64, CANN 9.3.0-beta.1 and PyTorch/torch_npu 2.13. Verify archive with adjacent checksum and extracted files with `sha256sum -c SHA256SUMS.txt`.

## Directory Layout

- `MegaKDA_Operator_Interface_Spec.xlsx` — Official 2-sheet Excel operator interface specification (`v6.6-RC13-S4D`, 0 breaking ABI change vs RC2..RC11, includes `S=8` `conv_state.size(1) >= 10` contract).
- `v65_rc5_roofline_dashboard.html` & `v63_roofline_dashboard.html` — Interactive Unified Hardware Roofline Dashboard (`82/82` cells, `sha12=88b5ccc4cf47`).
- `cann9.2+-torch2.13/` — Single prebuilt 32-TU cross-CANN (`9.2.0` & `9.3.0`) `libmega_kda_cce.so` binary (`50,025,888 B`, `sha256=47d6dd3b8b526a9fc89fe337d24750cfc8ad7a05fbb1d52b62103445c04a35a4`), `build_info.json`, and Python adapters (`mega_kda_cce.py`, `mega_recurrent_kda.py`).
- `MANIFEST.json` — Machine-readable release manifest.
- `build_from_source.sh` — Standalone 32-TU source rebuild script with automated SASS spill & ABI load audit.
- `install_into_sglang.sh` — Drop-in installer into `sgl-kernel-npu` / SGLang exporting `mega_recurrent_kda`, `mega_kda_tp`, `KdaTpCommContext`, `create_kda_tp_comm`, and `commit_kda_replayssm`.
- `SHA256SUMS.txt` — Full package SHA-256 verification manifest.
- `README.md`, `RELEASE_NOTES.md`, `DESIGN.md`, `SGLANG_REPLAYSSM_INTEGRATION.md`, `SGLANG_REPLAYSSM_STATE_POOL_AUDIT.md` — Release, architecture, integration, and audit documentation.
- `source/` — Complete `sgl-kernel-npu` operator source tree exported cleanly from committed `v6.6-RC13-S4D` (`d8a736e9383828c6915cd21895621ef3d7220eb0`).
- `examples/` & `tests/` — Standalone runnable examples (`example_kda_tp_v66_rc13_s4d.py`, `example_replayssm_no_intermediate.py`) and sanitized verification suites (`verify_tp8_fp32.py`, `verify_v66_rc2_8card.py`, `golden_t013.py`, `fast7.py`, `verify_dropin.py`, `test_mega_kda_*.py`).

## Quick Install & Verify

```bash
# Drop-in upgrade into active SGLang / sgl_kernel_npu environment (CANN 9.2 or CANN 9.3, PyTorch 2.13)
bash install_into_sglang.sh

# Run 8-card Independent Pure-PyTorch FP32 TP8 verifier (36/36: BOTH BF16 & MXFP8)
torchrun --nproc_per_node=8 tests/verify_tp8_fp32.py ./cann9.2+-torch2.13

# Run 8-card KDA-TP full matrix + NPUGraph verification (52/52 + 200x replays)
torchrun --nproc_per_node=8 tests/verify_v66_rc2_8card.py

# Run single-card golden parity + DET-50x + NPUGraph verification (47/47)
python3 tests/golden_t013.py ./cann9.2+-torch2.13

# Run 8-card KDA-TP standalone example (Primary BF16 hidden_states with hidden_states_scale=None + NPUGraph)
torchrun --nproc_per_node=8 examples/example_kda_tp_v66_rc13_s4d.py --so-dir ./cann9.2+-torch2.13
# Or with pre-quantized MXFP8 input (100% backward-compatible):
torchrun --nproc_per_node=8 examples/example_kda_tp_v66_rc13_s4d.py --so-dir ./cann9.2+-torch2.13 --input-mode mxfp8
```

## Canonical Final-State KDA-TP Call Snippet (Primary BF16 `hidden_states` Path)

```python
from sgl_kernel_npu.operators.attention.kda import create_kda_tp_comm, mega_kda_tp

# Automatically verifies 8-rank effective AI Core consensus on creation
comm = create_kda_tp_comm(
    rank=tp_rank,
    world_size=8,
    max_local_tokens=B_local * T,
    hidden_size=7168,
    process_group=tp_group,
)
# Optional one-time per-bucket dispatch consensus guard before NPUGraph capture (0 hot-path overhead)
comm.check_dispatch_consensus(b_local=B_local, seq_len=T)

# Canonical Final-State KDA-TP API (Primary SGLang Production Format):
# - Rank-local BF16 hidden_states [B_local*T, H] with hidden_states_scale=None
# - For S=8 (MTP7), ensure conv_state.size(1) >= S + 2 = 10 and ring_len in {8, 16}
# - Rank-ordered global slots / history / pending (hole rows marked -1, pad_slot_id=-1)
# - query_start_loc=None, seq_len=T, out=out_local_buf, comm=comm
# - Returns rank-local out_local [B_local*T, H] BF16 with hole rows strictly 0.0
out = mega_kda_tp(
    x_local_bf16, qkv_w, fa_w, fb_w, beta_w, None, norm_w, o_w, conv_w,
    conv_state, rec_state, conv_idx, ssm_idx, conv_acc, num_acc,
    A_log, dt_bias, scale, lower_bound, rms_norm_eps,
    replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
    checkpoint_state_indices=ssm_idx, pad_slot_id=-1,
    output_gate_a_weight=ga_w, output_gate_b_weight=gb_w, seq_len=T,
    qkv_projection_weight_scale=qkv_sc, decay_projection_a_weight_scale=fa_sc,
    beta_projection_weight_scale=beta_sc, output_projection_weight_scale=o_sc,
    output_gate_a_weight_scale=ga_sc,
    hidden_states_scale=None,  # Primary SGLang BF16 input (or pass [B_local*T, H//64, 2] for pre-quantized MXFP8)
    out=out_local_buf,         # [B_local*T, H] BF16 in-place buffer
    comm=comm,                 # injects tp_peer_sym_ptrs, tp_rank, tp_world_size, tp_epoch
)

comm.close()
```
