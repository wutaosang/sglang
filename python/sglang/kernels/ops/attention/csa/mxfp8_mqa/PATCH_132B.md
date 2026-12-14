# Vendored mxfp8_mqa --- in-project patch

This is a vendored copy of the MXFP8-MQA-Ascend950 package. It is patched
in-project for the GLM-CSA indexer:

- `paged.py::paged_unpack_mx128` unpacks a **132B per-block row** page layout
  (`[128B e4m3 payload | 4B E8M0 scales]` per block, 128 blocks/page =
  16896B), not the delivered P128 interleaved layout.
  - `payload[r,w] = page[r*33 + w]` (w=0..31; 132 = 33 int32, d-major)
  - `sf[g,r] = Cast(uint16, page[r*33 + 32] >> (g*16))`
- `api.py` docstrings: "P128" -> "132B-row".

See the top-level `mxfp8_mqa/PATCH_132B.md` for the matching oracle/README patch
and the byte-layout spec. The other kernel files (`score.py`, `prefill_*.py`,
`decode_reuse.py`) are unmodified.
