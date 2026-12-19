"""Compare fixed-width TileLang metadata with the unfused implementation."""

from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.glm_csa_backend import GlmCsaMetadata


def test_metadata(device="npu"):
    pool = SimpleNamespace(
        csa_ring_size=13,
        indexer_page_table=lambda x: x[:, ::4] // 8,
        csa_block_table=lambda x: x // 2,
        csa_comp_kv=[torch.empty(8)],
        csa_idx_comp_kv=[torch.empty(8)],
        csa_block_is_local=lambda x: x >= 0,
        csa_block_to_local=lambda x: x,
    )
    fields = "ghost cycle_table row_request seqused_clean start_pos_clean compress_start_pos_t comp_block_ids comp_offsets_i32 raw_idx indexer_key_lens".split()
    for bs, dn in [(1, 1), (17, 1), (17, 3), (33, 6), (16, 8), (9, 9)]:
        for ratio in (2, 3):
            ref, fast = [GlmCsaMetadata(bs, dn, 17, 7, ratio, device) for _ in range(2)]
            ref._fused_metadata = False
            fast._fused_metadata = True
            table = torch.arange(bs * 130, device=device, dtype=torch.int32).view(
                bs, 130
            )[:, ::2]
            table[0, 1] = -1
            rows = torch.arange(bs, device=device, dtype=torch.int32)
            ptrs = None
            for pad in (0, bs // 2, bs, 0):
                fb = SimpleNamespace(
                    num_padding=pad,
                    seq_lens=(rows * 7 + pad) % 68,
                    req_pool_indices=rows.flip(0),
                )
                positions = (torch.arange(2 * bs * dn, device=device) - 3)[::2]
                for meta in (ref, fast):
                    meta.update(
                        fb,
                        table,
                        positions,
                        pool,
                        ratio,
                        dn > 1 and pad == 0,
                        is_extend=dn > 1 and pad != 0,
                    )
                for field in fields:
                    torch.testing.assert_close(
                        getattr(ref, field),
                        getattr(fast, field),
                        rtol=0,
                        atol=0,
                        msg=field,
                    )
                current = [getattr(fast, f).data_ptr() for f in fields]
                assert ptrs is None or ptrs == current
                ptrs = current


if __name__ == "__main__":
    test_metadata()
