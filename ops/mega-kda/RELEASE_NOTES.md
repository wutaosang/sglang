# MegaKDA-CCE v6.6-RC13-S4D · Ascend 950DT

Integration candidate built from `d8a736e9383828c6915cd21895621ef3d7220eb0` on 2026-12-21. The package identifier refers to this snapshot, not a Git tag. External interface remains compatible with v6.6-RC12.

## Verification available at packaging

The S=8 TP8 specialization passed 144/144 independent FP32 comparisons and 2/2 DET-20x checks. Its 20/20 cold-cache ABBA cases beat S4B. Full release regression is pending.

Prebuilt library targets Linux aarch64, CANN 9.3.0-beta.1 and PyTorch/torch_npu 2.13. Verify archive with adjacent checksum and extracted files with `sha256sum -c SHA256SUMS.txt`.
