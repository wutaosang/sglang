"""GLM-CSA's PD wire:
- StateType.MAMBA carries the KDA conv/temporal state plus CsaRingPool's three
  per-slot continuation rings (csa_state, csa_idx_state, raw_state), addressed
  by MambaPool slot.
- StateType.CSA_COMPRESSED and StateType.CSA_IDX_COMPRESSED carry the two
  block-compressed caches, addressed by token page.
- Main KV is empty for non-speculative GLM-CSA (the full-attention pool is a
  one-row placeholder) and holds only the NEXTN/EAGLE MLA/DSA draft KV when
  speculative decoding is enabled.
"""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import mx_row_width
from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.mooncake.conn import (
    _LAYER_PAIRED_REPLICATED_STATE_TYPES,
    _REPLICATED_STATE_TYPES,
    MooncakeKVManager,
)
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    check_stage_state_wires,
    check_state_wire,
    get_dsa_seed_metadata_dim,
    get_dsa_tail_state_indices,
    get_kv_transfer_buf_infos,
    setup_state_kv_args,
    state_wire,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
    LayerSplitNPUMLATokenToKVPool,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache.glm_csa_memory_pool import (
    GlmCsaTokenToKVPool,
    _glm_csa_ring_size,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MambaPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    NoOpMLATokenToKVPool,
)
from sglang.srt.mem_cache.ple_state_pool import CsaRingPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NUM_LAYERS = 6
HEAD_DIM, INDEX_HEAD_DIM = 64, 32
RATIO, COFF, RING, PAGE_SIZE, TOKENS = 2, 2, 4, 4, 16
BLOCKS = PAGE_SIZE // RATIO
PAGE_CACHES = ("csa_comp_kv", "csa_idx_comp_kv")
CSA_TYPES = (
    StateType.CSA_COMPRESSED,
    StateType.CSA_IDX_COMPRESSED,
)


def _page(buf, page):
    """``buf``'s rows for one token page: the blocks the page's tokens form."""
    return buf[page * BLOCKS : (page + 1) * BLOCKS]


def _mamba_pool(*, slots=3, kda_layers=(0, 2, 3, 5), kda_heads=4):
    """A CPU MambaPool carrying KDA conv/temporal tensors and slot siblings
    (such as CsaRingPool), using the production MambaPool transfer methods."""
    pool = object.__new__(MambaPool)
    pool.size = slots
    pool.mamba_layer_ids = list(kda_layers)
    pool.conv_slice_axis = 0
    pool.conv_shard_groups = None
    pool.enable_memory_saver = False
    pool._slot_siblings = ()
    pool.mamba_cache = SimpleNamespace(
        conv=[
            torch.zeros(
                (len(kda_layers), slots + 1, kda_heads, 3), dtype=torch.bfloat16
            )
        ],
        temporal=torch.zeros(
            (len(kda_layers), slots + 1, kda_heads, 4, 4), dtype=torch.float32
        ),
    )
    return pool


def _csa_pool(
    *,
    layers=(1, 4),
    kda_layers=(0, 2, 3, 5),
    request_slots=3,
    page_size=PAGE_SIZE,
    packed_kv=False,
    indexer_p128=False,
    ring=RING,
    kda_heads=4,
    dcp_size=1,
):
    """A GlmCsaTokenToKVPool holding the buffers its __init__ allocates, on the
    CPU, with its CsaRingPool registered as a slot sibling on MambaPool."""
    pool = object.__new__(GlmCsaTokenToKVPool)
    pool.csa_head_dim = HEAD_DIM
    pool.csa_index_head_dim = INDEX_HEAD_DIM
    pool.csa_ratio = RATIO
    pool.csa_coff = COFF
    pool.csa_page_size = page_size
    pool.csa_ring_size = ring
    pool.csa_dcp_size = dcp_size
    pool.csa_kv_mxfp8 = packed_kv
    pool.csa_indexer_p128 = indexer_p128
    pool.full_attention_layer_id_mapping = {layer: i for i, layer in enumerate(layers)}
    pool.mamba_pool = _mamba_pool(
        slots=request_slots, kda_layers=kda_layers, kda_heads=kda_heads
    )
    if layers:
        pool.csa_ring_pool = pool.build_ring_pool(device="cpu")
        pool.csa_state = [
            pool.csa_ring_pool.layer_cache(layer_id).reshape(
                -1, pool.csa_ring_pool.head_width
            )
            for layer_id in pool.csa_ring_pool.layer_map
        ]
        pool.csa_idx_state = [
            pool.csa_ring_pool.layer_index_cache(layer_id).reshape(
                -1, pool.csa_ring_pool.index_width
            )
            for layer_id in pool.csa_ring_pool.layer_map
        ]
        pool.csa_num_request_slots = pool.csa_ring_pool.size + 1
    else:
        pool.csa_ring_pool = None
        pool.csa_state = []
        pool.csa_idx_state = []
        pool.csa_num_request_slots = request_slots + 1

    page_rows = TOKENS // RATIO + 2
    kv_width = mx_row_width(HEAD_DIM) if packed_kv else HEAD_DIM
    kv_dtype = torch.uint8 if packed_kv else torch.bfloat16
    idx_width = mx_row_width(INDEX_HEAD_DIM) if indexer_p128 else INDEX_HEAD_DIM
    idx_dtype = torch.uint8 if indexer_p128 else torch.bfloat16
    pool.csa_comp_kv = [
        torch.zeros((page_rows, kv_width), dtype=kv_dtype) for _ in layers
    ]
    pool.csa_idx_comp_kv = [
        torch.zeros((page_rows, idx_width), dtype=idx_dtype) for _ in layers
    ]
    pool.full_kv_pool = object.__new__(NoOpMLATokenToKVPool)
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: pool.full_kv_pool
    )
    return pool


def _storage(pool, *, draft=None):
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(
        None, allocator, draft_token_to_kv_pool=draft, num_hidden_layers=NUM_LAYERS
    )


def _npu_mla_draft_pool(
    *,
    layer_num=1,
    num_pages=TOKENS // PAGE_SIZE,
    packed_c8=False,
    rope_dim=16,
    with_scale=True,
    kpool_compress=False,
    request_slots=3,
):
    """An NPUMLATokenToKVPool shaped like GLM-CSA's Ascend NEXTN draft pool."""
    pool = object.__new__(NPUMLATokenToKVPool)
    pool.is_draft_worker = True
    pool.use_combined_kv_buffer = False
    pool.dsa_kv_cache_store_c8 = packed_c8
    pool.kr_cache_dim = 0 if packed_c8 else rope_dim
    pool.dcp_size = 1
    pool.start_layer = 0
    pool.layer_num = layer_num
    pool.page_size = PAGE_SIZE
    pool.index_head_dim = INDEX_HEAD_DIM
    pool.indexer_layer_ids = tuple(range(layer_num))
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: None
    )
    k_width, k_dtype = (80, torch.uint8) if packed_c8 else (HEAD_DIM, torch.bfloat16)
    pool.k_buffer = [
        torch.zeros((num_pages, PAGE_SIZE, 1, k_width), dtype=k_dtype)
        for _ in range(layer_num)
    ]
    pool.v_buffer = [
        torch.zeros((num_pages, PAGE_SIZE, 1, pool.kr_cache_dim), dtype=torch.bfloat16)
        for _ in range(layer_num)
    ]
    idx_dtype = torch.int8 if with_scale else torch.bfloat16
    pool.index_k_buffer = [
        torch.zeros((num_pages, PAGE_SIZE, 1, INDEX_HEAD_DIM), dtype=idx_dtype)
        for _ in range(layer_num)
    ]
    pool.index_k_scale_buffer = (
        [
            torch.zeros((num_pages, PAGE_SIZE, 1, 1), dtype=torch.float32)
            for _ in range(layer_num)
        ]
        if with_scale
        else None
    )
    pool.kpool_use_compress = kpool_compress
    pool.index_kpool = 2 if kpool_compress else 1
    pool.tail_extra_slots = 1 if kpool_compress else 0
    if kpool_compress:
        tail_width = pool.index_kpool + pool.tail_extra_slots
        pool._compress_tail_k = [
            torch.zeros(
                (request_slots, tail_width, INDEX_HEAD_DIM), dtype=torch.bfloat16
            )
            for _ in range(layer_num)
        ]
        pool._compress_tail_score = [
            torch.zeros(
                (request_slots, tail_width, INDEX_HEAD_DIM), dtype=torch.bfloat16
            )
            for _ in range(layer_num)
        ]
    return pool


def _dsa_draft_pool(
    *,
    layer_num=1,
    num_pages=TOKENS // PAGE_SIZE,
    kpool_compress=False,
    request_slots=3,
):
    """A DSATokenToKVPool shaped like GLM-CSA's GPU NEXTN draft pool."""
    pool = object.__new__(DSATokenToKVPool)
    pool.use_dsa = False
    pool.start_layer = 0
    pool.layer_num = layer_num
    pool.page_size = PAGE_SIZE
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: None
    )
    pool.kv_buffer = [
        torch.zeros((num_pages * PAGE_SIZE, 1, HEAD_DIM), dtype=torch.bfloat16)
        for _ in range(layer_num)
    ]
    index_pages = [
        torch.zeros((num_pages, PAGE_SIZE, INDEX_HEAD_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    ]
    pool.index_k_pages = index_pages
    pool.index_key_cache = SimpleNamespace(
        state_buf_infos=lambda: (
            [buf.data_ptr() for buf in index_pages],
            [buf.nbytes for buf in index_pages],
            [buf[0].nbytes for buf in index_pages],
        )
    )
    pool.kpool_use_compress = kpool_compress
    pool.index_kpool = 4 if kpool_compress else 1
    pool.tail_extra_slots = 1 if kpool_compress else 0
    if kpool_compress:
        tail_width = pool.index_kpool + pool.tail_extra_slots
        pool._compress_tail_k = [
            torch.zeros(
                (request_slots, tail_width, INDEX_HEAD_DIM), dtype=torch.bfloat16
            )
            for _ in range(layer_num)
        ]
        pool._compress_tail_score = [
            torch.zeros(
                (request_slots, tail_width, INDEX_HEAD_DIM), dtype=torch.bfloat16
            )
            for _ in range(layer_num)
        ]
    return pool


def _mla_draft_pool(*, layer_num=1, num_pages=TOKENS // PAGE_SIZE):
    """A plain MLATokenToKVPool draft (latent KV only, no indexer state)."""
    pool = object.__new__(MLATokenToKVPool)
    pool.start_layer = 0
    pool.layer_num = layer_num
    pool.page_size = PAGE_SIZE
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: None
    )
    pool.kv_buffer = [
        torch.zeros((num_pages * PAGE_SIZE, 1, HEAD_DIM), dtype=torch.bfloat16)
        for _ in range(layer_num)
    ]
    return pool


def _register(pool, *, draft=None):
    """What a PD peer registers of ``pool`` (and optional ``draft``), through
    the production registration path."""
    storage = _storage(pool, draft=draft)
    kv_args = KVArgs()
    setup_state_kv_args(
        kv_args, storage, draft_token_to_kv_pool=draft, total_kv_layers=NUM_LAYERS
    )
    kv_data_ptrs, kv_data_lens, kv_item_lens = get_kv_transfer_buf_infos(storage)
    num_draft_entries = 0
    if draft is not None:
        draft_ptrs, draft_lens, draft_item_lens = draft.get_contiguous_buf_infos()
        kv_data_ptrs += draft_ptrs
        kv_data_lens += draft_lens
        kv_item_lens += draft_item_lens
        num_draft_entries = len(draft_ptrs)
    kv_args.kv_data_ptrs = kv_data_ptrs
    kv_args.kv_data_lens = kv_data_lens
    kv_args.kv_item_lens = kv_item_lens
    kv_args.num_draft_entries = num_draft_entries
    kv_args.kv_layer_ids = build_kv_layer_ids(
        token_to_kv_pool=pool,
        draft_token_to_kv_pool=draft,
        num_draft_entries=num_draft_entries,
        num_hidden_layers=NUM_LAYERS,
        storage=storage,
    )
    kv_args.page_size = pool.csa_page_size
    kv_args.prefill_start_layer = 0
    kv_args.prefill_end_layer = NUM_LAYERS
    return kv_args


def _paint(pool):
    """Fill every live KDA state slot, CsaRingPool ring slot, and compressed KV
    row with a distinct non-zero value so any wrong stride, slot, page, or
    cache immediately shows up in the received bytes."""
    mamba = pool.mamba_pool
    for li, lid in enumerate(mamba.mamba_layer_ids):
        for slot in range(1, mamba.size + 1):
            for head in range(mamba.mamba_cache.conv[0].shape[2]):
                mamba.mamba_cache.conv[0][li, slot, head].fill_(
                    float(1 + lid * 13 + slot * 7 + head)
                )
                mamba.mamba_cache.temporal[li, slot, head].fill_(
                    float(101 + lid * 17 + slot * 11 + head)
                )

    ring_pool = pool.csa_ring_pool
    if ring_pool is not None and ring_pool.enabled:
        ring_pool.state[:, 0].zero_()
        ring_pool.idx_state[:, 0].zero_()
        ring_pool.raw_state[:, 0].zero_()
        for lid, li in ring_pool.layer_map.items():
            for slot in range(1, ring_pool.size + 1):
                for r in range(ring_pool.ring_size):
                    ring_pool.state[li, slot, r].fill_(
                        float(1 + lid * 29 + slot * 13 + r)
                    )
                    ring_pool.idx_state[li, slot, r].fill_(
                        float(51 + lid * 31 + slot * 17 + r)
                    )
                    ring_pool.raw_state[li, slot, r].fill_(
                        float(1 + ((lid * 19 + slot * 7 + r) % 97))
                    )

    for cache, name in enumerate(PAGE_CACHES):
        for layer, buf in enumerate(getattr(pool, name)):
            for row in range(buf.shape[0] - 1):
                value = 1 + cache * 61 + layer * 23 + row
                buf[row].fill_(value if buf.dtype == torch.uint8 else float(value))


def _zero_ring_pool(pool):
    """Zero a destination CsaRingPool (allocated with torch.empty) so tests can
    verify untouched slots stay zero."""
    ring_pool = pool.csa_ring_pool
    if ring_pool is not None and ring_pool.enabled:
        ring_pool.state.zero_()
        ring_pool.idx_state.zero_()
        ring_pool.raw_state.zero_()


def _copy_bytes(session, blocks):
    for src, dst, length in blocks:
        ctypes.memmove(dst, src, length)
    return 0


def _send_states(
    prefill_kv_args,
    decode_kv_args,
    *,
    src_mamba_slot,
    dst_mamba_slot,
    src_pages,
    dst_pages,
    pp_size=1,
    attn_tp_size=1,
    dst_attn_tp_size=1,
    engine_rank=0,
    dst_tp_rank=0,
):
    """One request's KDA + CsaRingPool state (StateType.MAMBA) and compressed
    CSA pages (CSA_COMPRESSED, CSA_IDX_COMPRESSED) from prefill to decode
    through the production MooncakeKVManager send path."""
    manager = object.__new__(MooncakeKVManager)
    manager.request_status = {42: KVPoll.Transferring}
    manager.attn_tp_size = attn_tp_size
    manager.state_tp_size = attn_tp_size
    manager.pp_size = pp_size
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = True
    manager.state_strides_validated = set()
    manager.enable_custom_mem_pool = False
    manager.max_transfer_batch_indices = 0
    prefill_kv_args.engine_rank = engine_rank
    manager.kv_args = prefill_kv_args
    attach_mooncake_transport(
        manager,
        engine_writes(_copy_bytes),
        state=prefill_kv_args.state_data_ptrs,
        peer_state=decode_kv_args.state_data_ptrs,
        sessions=("session",),
    )
    src_pages, dst_pages = list(src_pages), list(dst_pages)
    src_mamba = None if src_mamba_slot is None else [src_mamba_slot]
    dst_mamba = [] if dst_mamba_slot is None else [dst_mamba_slot]
    req = SimpleNamespace(
        room=42,
        mooncake_session_id="session",
        dst_state_indices=[dst_mamba, dst_pages, dst_pages],
    )
    decode_info = SimpleNamespace(
        dst_attn_tp_size=dst_attn_tp_size,
        dst_tp_rank=dst_tp_rank,
        dst_state_data_ptrs=decode_kv_args.state_data_ptrs,
        dst_state_item_lens=decode_kv_args.state_item_lens,
        dst_state_dim_per_tensor=decode_kv_args.state_dim_per_tensor,
        dst_state_layer_ids=decode_kv_args.state_layer_ids,
    )
    with get_context().override_server_args(enable_unified_memory=False):
        return manager.maybe_send_extra(
            req,
            [src_mamba, src_pages, src_pages],
            None,
            target_rank_registration_info=decode_info,
        )


class TestGlmCsaRegistration(CustomTestCase):
    def test_registers_mamba_with_csa_rings_then_two_compressed_caches_and_no_main_kv(
        self,
    ):
        pool = _csa_pool()
        kv_args = _register(pool)
        self.assertEqual(kv_args.state_types, [StateType.MAMBA, *CSA_TYPES])
        self.assertTrue(kv_args.is_hybrid_mla_backend)
        # The full-attention pool is a one-row placeholder: registering it as
        # main KV would claim page-size items it does not hold.
        self.assertEqual(
            (kv_args.kv_data_ptrs, kv_args.kv_data_lens, kv_args.kv_item_lens),
            ([], [], []),
        )
        region = _storage(pool).regions("kv")
        self.assertEqual(
            (region.ptrs, region.lens, region.item_lens, region.layer_ids),
            ((), (), (), ()),
        )
        # Entry 0 is StateType.MAMBA: KDA conv (4 layers) + temporal (4 layers)
        # + CsaRingPool (3 rings x 2 CSA layers = 6 entries).
        ring_pool = pool.csa_ring_pool
        self.assertIsInstance(ring_pool, CsaRingPool)
        kda_entries = 2 * len(pool.mamba_pool.mamba_layer_ids)
        self.assertEqual(len(kv_args.state_data_ptrs[0]), kda_entries + 3 * 2)
        # The 3 CsaRingPool tensors per CSA layer are marked replicated (dim=0)
        # and tagged with their global CSA layer id.
        self.assertEqual(kv_args.state_dim_per_tensor[0][kda_entries:], [0] * 6)
        self.assertEqual(
            kv_args.state_layer_ids[0][kda_entries:], [1, 1, 1, 4, 4, 4]
        )
        self.assertEqual(
            kv_args.state_data_ptrs[0][kda_entries:],
            [
                ring_pool.state[0].data_ptr(),
                ring_pool.idx_state[0].data_ptr(),
                ring_pool.raw_state[0].data_ptr(),
                ring_pool.state[1].data_ptr(),
                ring_pool.idx_state[1].data_ptr(),
                ring_pool.raw_state[1].data_ptr(),
            ],
        )
        # Entries 1 and 2 are the two page-indexed compressed CSA caches.
        for entry, (state_type, name) in enumerate(zip(CSA_TYPES, PAGE_CACHES), 1):
            self.assertEqual(kv_args.state_types[entry], state_type)
            self.assertEqual(
                kv_args.state_data_ptrs[entry],
                [buf.data_ptr() for buf in getattr(pool, name)],
            )
            self.assertEqual(kv_args.state_layer_ids[entry], [1, 4])

    def test_item_lengths_follow_each_buffers_real_row_width(self):
        """Each CsaRingPool item is one slot's whole ring; each compressed page
        item is the rows one token page's blocks live in. The row width follows
        the buffer's stored format (bf16, MXFP8 KV, MXFP8 p128 indexer)."""
        for packed_kv, indexer_p128, kv_row, idx_row in (
            (False, False, 2 * HEAD_DIM, 2 * INDEX_HEAD_DIM),
            (True, False, mx_row_width(HEAD_DIM), 2 * INDEX_HEAD_DIM),
            (True, True, mx_row_width(HEAD_DIM), mx_row_width(INDEX_HEAD_DIM)),
        ):
            with self.subTest(packed_kv=packed_kv, indexer_p128=indexer_p128):
                pool = _csa_pool(packed_kv=packed_kv, indexer_p128=indexer_p128)
                kv_args = _register(pool)
                kda_entries = 2 * len(pool.mamba_pool.mamba_layer_ids)
                state_item = RING * 4 * (2 * COFF * HEAD_DIM)
                idx_state_item = RING * 4 * (2 * COFF * INDEX_HEAD_DIM)
                raw_state_item = RING * 2 * HEAD_DIM
                self.assertEqual(
                    kv_args.state_item_lens[0][kda_entries:],
                    [state_item, idx_state_item, raw_state_item] * 2,
                )
                self.assertEqual(
                    kv_args.state_data_lens[0][kda_entries:],
                    [4 * state_item, 4 * idx_state_item, 4 * raw_state_item] * 2,
                )
                self.assertEqual(kv_args.state_item_lens[1], [BLOCKS * kv_row] * 2)
                self.assertEqual(kv_args.state_item_lens[2], [BLOCKS * idx_row] * 2)
                self.assertEqual(
                    kv_args.state_data_lens[1],
                    [(TOKENS // RATIO + 2) * kv_row] * 2,
                )
                self.assertEqual(
                    kv_args.state_data_lens[2],
                    [(TOKENS // RATIO + 2) * idx_row] * 2,
                )
                if packed_kv:
                    self.assertNotEqual(kv_row & (kv_row - 1), 0)
                if indexer_p128:
                    self.assertNotEqual(idx_row & (idx_row - 1), 0)

    def test_a_page_size_that_is_no_multiple_of_the_ratio_is_refused(self):
        with self.assertRaisesRegex(ValueError, "multiple of"):
            _register(_csa_pool(page_size=3))

    def test_dcp_sharded_pool_is_refused(self):
        with self.assertRaisesRegex(NotImplementedError, "decode context parallelism"):
            _register(_csa_pool(dcp_size=2))

    def test_unsupported_draft_pool_is_refused(self):
        for unsupported in (object(), object.__new__(MHATokenToKVPool)):
            with self.subTest(draft=type(unsupported).__name__):
                with self.assertRaisesRegex(NotImplementedError, "MLA/DSA draft"):
                    _register(_csa_pool(), draft=unsupported)

    def test_layer_ids_are_global_and_follow_the_buffers(self):
        pool = _csa_pool(layers=(4, 1))
        self.assertEqual(pool.get_csa_state_layer_ids(), [4, 1])
        self.assertEqual(_register(pool).state_layer_ids[1], [4, 1])
        self.assertEqual(_register(pool).state_layer_ids[2], [4, 1])

    def test_peers_pair_by_type_while_their_state_slot_counts_differ(self):
        """Prefill and decode may size their MambaPool/CsaRingPool differently;
        only the per-slot item layouts have to agree."""
        prefill = _register(_csa_pool(request_slots=3))
        decode = _register(_csa_pool(request_slots=5))
        self.assertNotEqual(prefill.state_data_lens[0], decode.state_data_lens[0])
        self.assertEqual(prefill.state_item_lens[0], decode.state_item_lens[0])
        check_state_wire(state_wire(prefill), state_wire(decode))
        self.assertEqual(
            state_wire(prefill),
            [["mamba", None]] + [[state_type.value, None] for state_type in CSA_TYPES],
        )

    def test_a_page_item_holds_exactly_the_rows_its_blocks_are_written_to(self):
        """``set_csa_comp`` stores the block ending at slot ``loc`` in row
        ``loc // ratio``; one page item must span just those rows."""
        pool = _csa_pool()
        _, _, item_lens = pool.get_csa_compressed_buf_infos()
        row_bytes = pool.csa_comp_kv[0][0].nbytes
        self.assertEqual(item_lens, [row_bytes * BLOCKS] * 2)
        for page in range(TOKENS // pool.csa_page_size):
            first = page * pool.csa_page_size // pool.csa_ratio
            last = (page + 1) * pool.csa_page_size // pool.csa_ratio
            self.assertEqual((last - first) * row_bytes, item_lens[0])
            self.assertEqual(
                sorted(
                    {
                        loc // pool.csa_ratio
                        for loc in range(
                            page * pool.csa_page_size, (page + 1) * pool.csa_page_size
                        )
                    }
                ),
                list(range(first, last)),
            )


class TestGlmCsaStateTransfer(CustomTestCase):
    SRC_SLOT, DST_SLOT = 2, 4

    def _transferred(
        self,
        *,
        packed_kv=False,
        indexer_p128=False,
        prefill_layers=(1, 4),
        prefill_kda_layers=(0, 2, 3, 5),
        src_slot=SRC_SLOT,
        dst_slot=DST_SLOT,
        src_pages=(1, 3),
        dst_pages=(0, 2),
        pp_size=1,
    ):
        prefill = _csa_pool(
            layers=prefill_layers,
            kda_layers=prefill_kda_layers,
            packed_kv=packed_kv,
            indexer_p128=indexer_p128,
        )
        decode = _csa_pool(
            request_slots=5,
            packed_kv=packed_kv,
            indexer_p128=indexer_p128,
        )
        _zero_ring_pool(decode)
        _paint(prefill)
        rc = _send_states(
            _register(prefill),
            _register(decode),
            src_mamba_slot=src_slot,
            dst_mamba_slot=dst_slot,
            src_pages=src_pages,
            dst_pages=dst_pages,
            pp_size=pp_size,
        )
        self.assertEqual(rc, 0)
        return prefill, decode

    def _assert_ring_slot(self, dst_tensor, src_tensor, *, src_slot, dst_slot):
        """Received ring at ``dst_slot`` matches ``src_slot`` and every other
        slot (including reserved slot 0) stays zero."""
        self.assertTrue(torch.equal(dst_tensor[dst_slot], src_tensor[src_slot]))
        others = torch.ones(dst_tensor.shape[0], dtype=torch.bool)
        others[dst_slot] = False
        self.assertFalse(bool(dst_tensor[others].any()))

    def _assert_pages(self, dst, src, moved=((1, 0), (3, 2))):
        for src_page, dst_page in moved:
            self.assertTrue(torch.equal(_page(dst, dst_page), _page(src, src_page)))
        touched = torch.zeros(dst.shape[0], dtype=torch.bool)
        for _, dst_page in moved:
            touched[dst_page * BLOCKS : (dst_page + 1) * BLOCKS] = True
        self.assertFalse(bool(dst[~touched].any()))

    def test_kda_and_all_three_csa_rings_travel_by_mamba_slot(self):
        """StateType.MAMBA transfers KDA conv/temporal plus CsaRingPool's
        state, idx_state, and raw_state from prefill's mamba slot to decode's."""
        for packed_kv, indexer_p128 in (
            (False, False),
            (True, False),
            (True, True),
        ):
            with self.subTest(packed_kv=packed_kv, indexer_p128=indexer_p128):
                prefill, decode = self._transferred(
                    packed_kv=packed_kv, indexer_p128=indexer_p128
                )
                # KDA conv & temporal landed at DST_SLOT.
                for li in range(len(prefill.mamba_pool.mamba_layer_ids)):
                    self._assert_ring_slot(
                        decode.mamba_pool.mamba_cache.conv[0][li],
                        prefill.mamba_pool.mamba_cache.conv[0][li],
                        src_slot=self.SRC_SLOT,
                        dst_slot=self.DST_SLOT,
                    )
                    self._assert_ring_slot(
                        decode.mamba_pool.mamba_cache.temporal[li],
                        prefill.mamba_pool.mamba_cache.temporal[li],
                        src_slot=self.SRC_SLOT,
                        dst_slot=self.DST_SLOT,
                    )
                # All three CsaRingPool rings (state, idx_state, raw_state) landed.
                for attr in ("state", "idx_state", "raw_state"):
                    src_t = getattr(prefill.csa_ring_pool, attr)
                    dst_t = getattr(decode.csa_ring_pool, attr)
                    for li in range(src_t.shape[0]):
                        with self.subTest(ring=attr, layer=li):
                            self._assert_ring_slot(
                                dst_t[li],
                                src_t[li],
                                src_slot=self.SRC_SLOT,
                                dst_slot=self.DST_SLOT,
                            )

    def test_compressed_pages_travel_by_token_page(self):
        for packed_kv, indexer_p128 in (
            (False, False),
            (True, False),
            (True, True),
        ):
            with self.subTest(packed_kv=packed_kv, indexer_p128=indexer_p128):
                prefill, decode = self._transferred(
                    packed_kv=packed_kv, indexer_p128=indexer_p128
                )
                for name in PAGE_CACHES:
                    for layer, (src, dst) in enumerate(
                        zip(getattr(prefill, name), getattr(decode, name))
                    ):
                        with self.subTest(cache=name, layer=layer):
                            self._assert_pages(dst, src)

    def test_a_stage_with_subset_of_layers_reaches_its_buffers_in_decode(self):
        """A PP stage registers only the KDA and CSA layers it holds; both
        StateType.MAMBA (including CsaRingPool) and the two compressed CSA
        caches pair by global layer id, not by position."""
        prefill, decode = self._transferred(
            prefill_layers=(4,),
            prefill_kda_layers=(3, 5),
            src_slot=1,
            dst_slot=3,
            src_pages=(2,),
            dst_pages=(3,),
            pp_size=2,
        )
        # Unowned KDA layers (0, 2) stay zero; owned layers (3, 5) landed.
        for li, lid in enumerate(decode.mamba_pool.mamba_layer_ids):
            dst_conv = decode.mamba_pool.mamba_cache.conv[0][li]
            dst_temp = decode.mamba_pool.mamba_cache.temporal[li]
            if lid in (3, 5):
                src_li = prefill.mamba_pool.mamba_layer_ids.index(lid)
                self._assert_ring_slot(
                    dst_conv,
                    prefill.mamba_pool.mamba_cache.conv[0][src_li],
                    src_slot=1,
                    dst_slot=3,
                )
                self._assert_ring_slot(
                    dst_temp,
                    prefill.mamba_pool.mamba_cache.temporal[src_li],
                    src_slot=1,
                    dst_slot=3,
                )
            else:
                self.assertFalse(bool(dst_conv.any()), f"KDA conv layer {lid}")
                self.assertFalse(bool(dst_temp.any()), f"KDA temporal layer {lid}")

        # Unowned CSA layer 1 (index 0) stays zero; owned layer 4 (index 1) landed.
        for attr in ("state", "idx_state", "raw_state"):
            dst_t = getattr(decode.csa_ring_pool, attr)
            src_t = getattr(prefill.csa_ring_pool, attr)
            self.assertFalse(bool(dst_t[0].any()), f"{attr} layer 1")
            self._assert_ring_slot(dst_t[1], src_t[0], src_slot=1, dst_slot=3)

        for name in PAGE_CACHES:
            self.assertFalse(bool(getattr(decode, name)[0].any()), f"{name} layer 1")
            self._assert_pages(
                getattr(decode, name)[1], getattr(prefill, name)[0], ((2, 3),)
            )

    def test_heterogeneous_attn_tp_transfers_sharded_kda_and_replicated_csa(self):
        """With prefill attn_tp=4 -> decode attn_tp=2, every prefill rank sends
        its KDA head shard while only the elected rank sends the replicated
        CsaRingPool rings (inside StateType.MAMBA) and compressed CSA pages."""
        # Prefill has 2 KDA heads per rank across 4 ranks (total 8 heads);
        # Decode has 4 KDA heads per rank across 2 ranks (total 8 heads).
        prefill_ranks = [_csa_pool(kda_heads=2, packed_kv=True, indexer_p128=True) for _ in range(4)]
        for p in prefill_ranks:
            _paint(p)
        # Distinct head values per prefill rank so head-slice assembly is checked.
        for r, p in enumerate(prefill_ranks):
            p.mamba_pool.mamba_cache.conv[0][:, self.SRC_SLOT].add_(float(r * 1000))
            p.mamba_pool.mamba_cache.temporal[:, self.SRC_SLOT].add_(float(r * 1000))

        decode_rank0 = _csa_pool(
            request_slots=5, kda_heads=4, packed_kv=True, indexer_p128=True
        )
        _zero_ring_pool(decode_rank0)
        decode_args = _register(decode_rank0)

        # Prefill ranks 0 and 1 write into decode rank 0 (heads 0..1 and 2..3).
        for p_rank in (0, 1):
            rc = _send_states(
                _register(prefill_ranks[p_rank]),
                decode_args,
                src_mamba_slot=self.SRC_SLOT,
                dst_mamba_slot=self.DST_SLOT,
                src_pages=(1, 3),
                dst_pages=(0, 2),
                attn_tp_size=4,
                dst_attn_tp_size=2,
                engine_rank=p_rank,
                dst_tp_rank=0,
            )
            self.assertEqual(rc, 0)

        # Decode rank 0 received both KDA head halves cleanly.
        for li in range(len(decode_rank0.mamba_pool.mamba_layer_ids)):
            expected_conv = torch.cat(
                [
                    prefill_ranks[0].mamba_pool.mamba_cache.conv[0][li, self.SRC_SLOT],
                    prefill_ranks[1].mamba_pool.mamba_cache.conv[0][li, self.SRC_SLOT],
                ],
                dim=0,
            )
            expected_temp = torch.cat(
                [
                    prefill_ranks[0].mamba_pool.mamba_cache.temporal[li, self.SRC_SLOT],
                    prefill_ranks[1].mamba_pool.mamba_cache.temporal[li, self.SRC_SLOT],
                ],
                dim=0,
            )
            self.assertTrue(
                torch.equal(
                    decode_rank0.mamba_pool.mamba_cache.conv[0][li, self.DST_SLOT],
                    expected_conv,
                )
            )
            self.assertTrue(
                torch.equal(
                    decode_rank0.mamba_pool.mamba_cache.temporal[li, self.DST_SLOT],
                    expected_temp,
                )
            )

        # Decode rank 0 received all 3 CsaRingPool rings + both compressed caches.
        for attr in ("state", "idx_state", "raw_state"):
            src_t = getattr(prefill_ranks[0].csa_ring_pool, attr)
            dst_t = getattr(decode_rank0.csa_ring_pool, attr)
            for li in range(src_t.shape[0]):
                self._assert_ring_slot(
                    dst_t[li], src_t[li], src_slot=self.SRC_SLOT, dst_slot=self.DST_SLOT
                )
        for name in PAGE_CACHES:
            for src, dst in zip(
                getattr(prefill_ranks[0], name), getattr(decode_rank0, name)
            ):
                self._assert_pages(dst, src)

    def test_a_peer_storing_another_row_width_is_rejected(self):
        """Mismatched MXFP8 KV or p128 indexer row width must be refused before
        any page of the mismatched cache is written."""
        cases = (
            (dict(packed_kv=False), dict(packed_kv=True), "CSA_COMPRESSED", "csa_comp_kv"),
            (
                dict(packed_kv=True, indexer_p128=False),
                dict(packed_kv=True, indexer_p128=True),
                "CSA_IDX_COMPRESSED",
                "csa_idx_comp_kv",
            ),
        )
        for prefill_kw, decode_kw, expected_state, rejected_attr in cases:
            with self.subTest(expected_state=expected_state):
                prefill_pool = _csa_pool(**prefill_kw)
                _paint(prefill_pool)
                decode_pool = _csa_pool(request_slots=5, **decode_kw)
                _zero_ring_pool(decode_pool)
                with self.assertRaisesRegex(
                    RuntimeError, f"{expected_state} layout differs"
                ):
                    _send_states(
                        _register(prefill_pool),
                        _register(decode_pool),
                        src_mamba_slot=None,
                        dst_mamba_slot=None,
                        src_pages=(1, 3),
                        dst_pages=(0, 2),
                    )
                self.assertFalse(bool(getattr(decode_pool, rejected_attr)[0].any()))

    def test_registration_already_rejects_a_decode_of_another_row_width(self):
        prefill = object.__new__(MooncakeKVManager)
        prefill.kv_args = _register(_csa_pool(packed_kv=True, indexer_p128=False))
        prefill.is_mla_backend = False
        prefill.is_hybrid_mla_backend = True
        prefill.pp_size = prefill.attn_tp_size = 1
        prefill.kv_shard_state_peer_only = False
        for decode_kw, expected_mismatch in (
            (dict(packed_kv=True, indexer_p128=False), None),
            (dict(packed_kv=False, indexer_p128=False), StateType.CSA_COMPRESSED),
            (dict(packed_kv=True, indexer_p128=True), StateType.CSA_IDX_COMPRESSED),
        ):
            with self.subTest(**decode_kw):
                decode = _register(_csa_pool(request_slots=5, **decode_kw))
                info = SimpleNamespace(
                    mooncake_session_id="decode",
                    dst_attn_tp_size=1,
                    dst_state_data_ptrs=decode.state_data_ptrs,
                    dst_state_item_lens=decode.state_item_lens,
                    dst_state_layer_ids=decode.state_layer_ids,
                )
                with get_context().override_server_args(enable_unified_memory=False):
                    fully_checked, reason = prefill._validate_peer_state_layout(info)
                if expected_mismatch is None:
                    self.assertTrue(fully_checked)
                    self.assertIsNone(reason)
                else:
                    self.assertFalse(fully_checked)
                    self.assertIn(
                        f"{expected_mismatch} item length mismatch", reason
                    )


class TestGlmCsaConnRouting(CustomTestCase):
    def test_the_caches_are_replicated_layer_paired_generic_state(self):
        manager = object.__new__(MooncakeKVManager)
        for state_type in CSA_TYPES:
            self.assertIn(state_type, _REPLICATED_STATE_TYPES)
            self.assertIn(state_type, _LAYER_PAIRED_REPLICATED_STATE_TYPES)
            self.assertTrue(manager._is_generic_kvcache_state_type(state_type))
            self.assertTrue(manager._requires_exact_state_index_match(state_type))

    def test_the_ascend_manager_routes_the_caches_the_same_way(self):
        from sglang.srt.disaggregation.ascend.conn import AscendKVManager

        manager = AscendKVManager.__new__(AscendKVManager)
        for state_type in CSA_TYPES:
            self.assertTrue(manager._is_generic_kvcache_state_type(state_type))
            self.assertTrue(manager._requires_exact_state_index_match(state_type))


class TestGlmCsaPdArgs(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
        self.enterContext(envs.SGLANG_DISAGG_STAGING_BUFFER.override(False))

    def _run(self, *, model_type="glm_csa", with_config=True, **kw):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )
        from sglang.srt.server_args import ServerArgs

        base = dict(
            model_path="dummy",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="ascend",
            disaggregation_decode_host_receive_threshold=1.0,
            dcp_size=1,
            speculative_algorithm=None,
            disaggregation_enable_kv_checksum=False,
            page_size=256,
        )
        base.update(kw)
        server_args = ServerArgs(**base)
        if with_config:
            # A configuration a fixture supplied is handed back as it is
            # (model_config_of); "dummy" itself names no checkpoint.
            server_args._model_config = SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type=model_type,
                    architectures=["GlmCsaForConditionalGeneration"],
                    get_text_config=lambda: SimpleNamespace(compress_ratio=2),
                )
            )
        # The hub is not reachable from every host this runs on, and a
        # connect to it waits there instead of failing: nothing may build a
        # model configuration in this hook.
        with patch(
            "sglang.srt.configs.model_config.ModelConfig.from_server_args",
            side_effect=AssertionError("the hook built a model configuration"),
        ) as build:
            handle_pd_disaggregation(server_args)
        build.assert_not_called()

    def test_the_supported_configuration_is_accepted(self):
        self._run()
        # The platform default applies later; the pool then checks it.
        self._run(page_size=None)
        # EAGLE / NEXTN speculative decoding is supported (case-insensitive,
        # before handle_speculative_decoding aliases NEXTN -> EAGLE).
        for algo in ("NEXTN", "EAGLE", "nextn", "eagle"):
            with self.subTest(speculative_algorithm=algo):
                self._run(speculative_algorithm=algo)
        # Non-PD launches are untouched.
        self._run(disaggregation_mode="null", dcp_size=2, page_size=255)

    def test_a_placeholder_model_path_resolves_nothing(self):
        # The pipeline returns before its model-specific steps for such a
        # path (arg_groups/pipeline.py), and so does the hook called directly:
        # the options below are refused for a GLM-CSA model once its
        # configuration is known.
        self._run(with_config=False, dcp_size=2, page_size=255)

    def test_another_model_is_not_checked(self):
        self._run(model_type="other", dcp_size=2, page_size=255)

    def test_unsupported_options_are_refused_up_front(self):
        for kw, message in (
            (dict(page_size=255), "multiple of its compress ratio"),
            (dict(dcp_size=2), "--dcp-size 2"),
            (dict(speculative_algorithm="EAGLE3"), "only EAGLE/NEXTN"),
            (dict(speculative_algorithm="DFLASH"), "only EAGLE/NEXTN"),
            (dict(speculative_algorithm="DSPARK"), "only EAGLE/NEXTN"),
            (dict(speculative_algorithm="STANDALONE"), "only EAGLE/NEXTN"),
            (dict(speculative_algorithm="NGRAM"), "only EAGLE/NEXTN"),
            (dict(disaggregation_enable_kv_checksum=True), "kv-checksum"),
        ):
            with self.subTest(**kw), self.assertRaisesRegex(ValueError, message):
                self._run(**kw)


class TestGlmCsaNextnDraftDisagg(CustomTestCase):
    def _make_manager(
        self,
        cls,
        prefill_kv_args,
        decode_kv_args,
        *,
        pp_size=1,
        attn_tp_size=1,
        engine_rank=0,
    ):
        manager = object.__new__(cls)
        manager.request_status = {42: KVPoll.Transferring}
        manager.attn_tp_size = attn_tp_size
        manager.state_tp_size = attn_tp_size
        manager.pp_size = pp_size
        manager.is_mla_backend = False
        manager.is_hybrid_mla_backend = True
        manager.state_strides_validated = set()
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        manager.kv_shard_state_peer_only = False
        manager.enable_deferred_decode_kv_release = False
        prefill_kv_args.engine_rank = engine_rank
        manager.kv_args = prefill_kv_args
        attach_mooncake_transport(
            manager,
            engine_writes(_copy_bytes),
            kv=prefill_kv_args.kv_data_ptrs,
            peer_kv=decode_kv_args.kv_data_ptrs,
            state=prefill_kv_args.state_data_ptrs,
            peer_state=decode_kv_args.state_data_ptrs,
            sessions=("session",),
        )
        return manager

    def test_npu_mla_draft_registers_draft_kv_only_and_same_three_states(self):
        """GLM-CSA NEXTN on Ascend NPU: main KV holds only the NPUMLATokenToKVPool
        draft entries (latent KV + optional rope V + indexer K + optional scale),
        remapped above num_hidden_layers; zero-width rope V (use_rope=false) is
        omitted so every registered buffer has positive length; state entries
        remain [MAMBA, CSA_COMPRESSED, CSA_IDX_COMPRESSED]."""
        for packed_c8, rope_dim, with_scale, expected_entries in (
            (False, 16, True, 4),
            (False, 16, False, 3),
            (False, 0, False, 2),
            (False, 0, True, 3),
            (True, 0, True, 3),
        ):
            with self.subTest(
                packed_c8=packed_c8, rope_dim=rope_dim, with_scale=with_scale
            ):
                pool = _csa_pool()
                draft = _npu_mla_draft_pool(
                    packed_c8=packed_c8, rope_dim=rope_dim, with_scale=with_scale
                )
                kv_args = _register(pool, draft=draft)
                self.assertEqual(kv_args.state_types, [StateType.MAMBA, *CSA_TYPES])
                self.assertTrue(kv_args.is_hybrid_mla_backend)
                self.assertEqual(kv_args.num_draft_entries, expected_entries)
                self.assertEqual(len(kv_args.kv_data_ptrs), expected_entries)
                self.assertTrue(all(length > 0 for length in kv_args.kv_data_lens))
                self.assertTrue(all(item > 0 for item in kv_args.kv_item_lens))
                self.assertEqual(kv_args.kv_layer_ids, [NUM_LAYERS] * expected_entries)
                expected_ptrs, expected_lens, expected_item_lens = (
                    draft.get_contiguous_buf_infos()
                )
                self.assertEqual(kv_args.kv_data_ptrs, expected_ptrs)
                self.assertEqual(kv_args.kv_data_lens, expected_lens)
                self.assertEqual(kv_args.kv_item_lens, expected_item_lens)

                # Layer-split group count agrees with emitted buffer groups.
                split = object.__new__(LayerSplitNPUMLATokenToKVPool)
                split.dsa_kv_cache_store_c8 = packed_c8
                split.kr_cache_dim = 0 if packed_c8 else rope_dim
                split.index_head_dim = INDEX_HEAD_DIM
                split.index_k_scale_buffer = draft.index_k_scale_buffer
                self.assertEqual(
                    split.get_kv_transfer_layer_span(expected_entries * 2), 2
                )

    def test_ascend_transfers_npu_draft_kv_for_pp1_and_pp2(self):
        """AscendKVManager transfers NPUMLATokenToKVPool draft KV pages on PP=1
        and on the last PP stage of PP=2 (packed C8, split BF16 with rope, and
        split BF16 with use_rope=false), while non-last PP stages skip empty
        main KV cleanly."""
        from sglang.srt.disaggregation.ascend.conn import AscendKVManager

        for packed_c8, rope_dim, with_scale in (
            (False, 16, True),
            (False, 0, False),
            (True, 0, True),
        ):
            for pp_size in (1, 2):
                with self.subTest(
                    packed_c8=packed_c8,
                    rope_dim=rope_dim,
                    with_scale=with_scale,
                    pp_size=pp_size,
                ):
                    prefill_pool = _csa_pool(layers=(4,) if pp_size > 1 else (1, 4))
                    prefill_draft = _npu_mla_draft_pool(
                        packed_c8=packed_c8, rope_dim=rope_dim, with_scale=with_scale
                    )
                    decode_pool = _csa_pool(request_slots=5)
                    decode_draft = _npu_mla_draft_pool(
                        packed_c8=packed_c8, rope_dim=rope_dim, with_scale=with_scale
                    )

                    # Paint every page of every active draft buffer distinctly.
                    for idx, (buf, _, _) in enumerate(
                        prefill_draft._get_disagg_buffer_entries()
                    ):
                        for page in range(buf.shape[0]):
                            val = 10 + idx * 17 + page
                            buf[page].fill_(
                                val
                                if buf.dtype in (torch.uint8, torch.int8)
                                else float(val)
                            )

                    prefill_args = _register(prefill_pool, draft=prefill_draft)
                    decode_args = _register(decode_pool, draft=decode_draft)
                    mgr = self._make_manager(
                        AscendKVManager, prefill_args, decode_args, pp_size=pp_size
                    )
                    src_pages = np.array([1, 3], dtype=np.int32)
                    dst_pages = np.array([0, 2], dtype=np.int32)
                    with get_context().override_server_args(
                        enable_unified_memory=False
                    ):
                        rc = mgr.send_kvcache(
                            "session",
                            src_pages,
                            decode_args.kv_data_ptrs,
                            dst_pages,
                            executor=None,
                            dst_layer_ids=decode_args.kv_layer_ids,
                        )
                    self.assertEqual(rc, 0)
                    for (src_buf, _, _), (dst_buf, _, _) in zip(
                        prefill_draft._get_disagg_buffer_entries(),
                        decode_draft._get_disagg_buffer_entries(),
                    ):
                        self.assertTrue(torch.equal(dst_buf[0], src_buf[1]))
                        self.assertTrue(torch.equal(dst_buf[2], src_buf[3]))
                        self.assertFalse(bool(dst_buf[1].any()))
                        self.assertFalse(bool(dst_buf[3].any()))

        # Non-last PP stage: draft is None, kv_data_ptrs is empty, decode has draft.
        pp0_args = _register(_csa_pool(layers=(1,)), draft=None)
        decode_args = _register(_csa_pool(request_slots=5), draft=_npu_mla_draft_pool())
        self.assertEqual(pp0_args.kv_data_ptrs, [])
        self.assertEqual(pp0_args.kv_layer_ids, [])
        check_stage_state_wires(
            [state_wire(pp0_args), state_wire(decode_args)],
            state_wire(decode_args),
        )
        pp0_mgr = self._make_manager(AscendKVManager, pp0_args, decode_args, pp_size=2)
        with get_context().override_server_args(enable_unified_memory=False):
            rc = pp0_mgr.send_kvcache(
                "session",
                np.array([0, 1], dtype=np.int32),
                decode_args.kv_data_ptrs,
                np.array([0, 1], dtype=np.int32),
                executor=None,
                dst_layer_ids=decode_args.kv_layer_ids,
            )
        self.assertEqual(rc, 0)

    def test_ascend_rejects_asymmetric_draft_kv_on_pp1_cleanly(self):
        """Prefill with NEXTN draft paired against a non-spec decode (no main KV)
        on PP=1 must raise RuntimeError via layer-id pairing, not IndexError."""
        from sglang.srt.disaggregation.ascend.conn import AscendKVManager

        prefill_args = _register(_csa_pool(), draft=_npu_mla_draft_pool())
        decode_args = _register(_csa_pool(request_slots=5), draft=None)
        mgr = self._make_manager(AscendKVManager, prefill_args, decode_args, pp_size=1)
        with get_context().override_server_args(enable_unified_memory=False):
            with self.assertRaises(RuntimeError):
                mgr.send_kvcache(
                    "session",
                    np.array([0], dtype=np.int32),
                    decode_args.kv_data_ptrs,
                    np.array([0], dtype=np.int32),
                    executor=None,
                    dst_layer_ids=decode_args.kv_layer_ids,
                )

    def test_dsa_draft_registers_and_transfers_kv_dsa_and_optional_tail(self):
        """GPU NEXTN draft (DSATokenToKVPool): latent KV goes in main KV,
        indexer cache in StateType.DSA, optional kpool tail in StateType.DSA_TAIL."""
        for kpool_compress in (False, True):
            with self.subTest(kpool_compress=kpool_compress):
                prefill_pool = _csa_pool()
                decode_pool = _csa_pool(request_slots=5)
                prefill_draft = _dsa_draft_pool(kpool_compress=kpool_compress)
                decode_draft = _dsa_draft_pool(
                    kpool_compress=kpool_compress, request_slots=5
                )

                # Paint draft KV pages, indexer pages, and optional tail rows.
                for page in range(TOKENS // PAGE_SIZE):
                    prefill_draft.kv_buffer[0][
                        page * PAGE_SIZE : (page + 1) * PAGE_SIZE
                    ].fill_(float(31 + page))
                    prefill_draft.index_k_pages[0][page].fill_(70 + page)
                if kpool_compress:
                    prefill_draft._compress_tail_k[0][2].fill_(5.0)
                    prefill_draft._compress_tail_score[0][2].fill_(9.0)

                prefill_args = _register(prefill_pool, draft=prefill_draft)
                decode_args = _register(decode_pool, draft=decode_draft)
                expected_states = [StateType.MAMBA, *CSA_TYPES, StateType.DSA]
                if kpool_compress:
                    expected_states.append(StateType.DSA_TAIL)
                self.assertEqual(prefill_args.state_types, expected_states)
                self.assertEqual(prefill_args.num_draft_entries, 1)
                self.assertEqual(prefill_args.kv_layer_ids, [NUM_LAYERS])

                # PP=2 stage wires: PP0 has no draft (3 states), PP1 has DSA (+tail).
                pp0_args = _register(_csa_pool(layers=(1,)), draft=None)
                check_stage_state_wires(
                    [state_wire(pp0_args), state_wire(prefill_args)],
                    state_wire(decode_args),
                )

                # get_dsa_tail_state_indices falls back to draft_pool cleanly.
                src_tail = get_dsa_tail_state_indices(
                    prefill_pool, 2, seq_len=10, draft_pool=prefill_draft
                )
                dst_tail = get_dsa_tail_state_indices(
                    decode_pool, 4, seq_len=10, draft_pool=decode_draft
                )
                if kpool_compress:
                    self.assertEqual(src_tail[0], 2)
                    self.assertEqual(dst_tail[0], 4)
                    self.assertEqual(src_tail[1:], dst_tail[1:])
                else:
                    self.assertEqual(src_tail, [])
                    self.assertEqual(dst_tail, [])

                mgr = self._make_manager(
                    MooncakeKVManager, prefill_args, decode_args, pp_size=1
                )
                src_pages = [1, 3]
                dst_pages = [0, 2]
                with get_context().override_server_args(enable_unified_memory=False):
                    rc_kv = mgr.send_kvcache(
                        "session",
                        np.array(src_pages, dtype=np.int32),
                        decode_args.kv_data_ptrs,
                        np.array(dst_pages, dtype=np.int32),
                        executor=None,
                        dst_layer_ids=decode_args.kv_layer_ids,
                    )
                    self.assertEqual(rc_kv, 0)
                    src_state_indices = [
                        None,
                        src_pages,
                        src_pages,
                        src_pages,
                    ]
                    dst_state_indices = [
                        None,
                        dst_pages,
                        dst_pages,
                        dst_pages,
                    ]
                    if kpool_compress:
                        src_state_indices.append(src_tail)
                        dst_state_indices.append(dst_tail)
                    req = SimpleNamespace(
                        room=42,
                        mooncake_session_id="session",
                        dst_state_indices=dst_state_indices,
                    )
                    decode_info = SimpleNamespace(
                        mooncake_session_id="session",
                        dst_attn_tp_size=1,
                        requires_dcp_relayout=False,
                        dst_kv_ptrs=decode_args.kv_data_ptrs,
                        dst_kv_item_lens=decode_args.kv_item_lens,
                        dst_kv_layer_ids=decode_args.kv_layer_ids,
                        dst_state_data_ptrs=decode_args.state_data_ptrs,
                        dst_state_item_lens=decode_args.state_item_lens,
                        dst_state_dim_per_tensor=decode_args.state_dim_per_tensor,
                        dst_state_layer_ids=decode_args.state_layer_ids,
                    )
                    self.assertIsNone(mgr._kv_layout_mismatch(decode_info))
                    fully_checked, reason = mgr._validate_peer_state_layout(decode_info)
                    self.assertTrue(fully_checked)
                    self.assertIsNone(reason)
                    rc_state = mgr.maybe_send_extra(
                        req,
                        src_state_indices,
                        executor=None,
                        target_rank_registration_info=decode_info,
                    )
                    self.assertEqual(rc_state, 0)

                # Verify draft latent KV + DSA index_k + optional DSA_TAIL landed.
                self.assertTrue(
                    torch.equal(
                        decode_draft.kv_buffer[0][:PAGE_SIZE],
                        prefill_draft.kv_buffer[0][PAGE_SIZE : 2 * PAGE_SIZE],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        decode_draft.kv_buffer[0][2 * PAGE_SIZE : 3 * PAGE_SIZE],
                        prefill_draft.kv_buffer[0][3 * PAGE_SIZE : 4 * PAGE_SIZE],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        decode_draft.index_k_pages[0][0],
                        prefill_draft.index_k_pages[0][1],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        decode_draft.index_k_pages[0][2],
                        prefill_draft.index_k_pages[0][3],
                    )
                )
                if kpool_compress:
                    # seq_len=10, pool_size=4 -> n_valid=2, start_phys=(10-2)%5=3 -> slots 3,4
                    self.assertTrue(
                        torch.equal(
                            decode_draft._compress_tail_k[0][4, 3:5],
                            prefill_draft._compress_tail_k[0][2, 3:5],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            decode_draft._compress_tail_score[0][4, 3:5],
                            prefill_draft._compress_tail_score[0][2, 3:5],
                        )
                    )

    def test_plain_mla_draft_registers_main_kv_with_no_extra_states(self):
        pool = _csa_pool()
        draft = _mla_draft_pool()
        kv_args = _register(pool, draft=draft)
        self.assertEqual(kv_args.state_types, [StateType.MAMBA, *CSA_TYPES])
        self.assertEqual(kv_args.num_draft_entries, 1)
        self.assertEqual(kv_args.kv_layer_ids, [NUM_LAYERS])

    def test_heterogeneous_attn_tp_elects_single_sender_for_replicated_draft_kv(self):
        """With prefill attn_tp=4 -> decode attn_tp=2, hybrid-MLA skips replicated
        draft KV on odd sub-ranks while keeping state enabled for TP-sharded KDA."""
        prefill_args = _register(_csa_pool(), draft=_npu_mla_draft_pool())
        decode_args = _register(_csa_pool(request_slots=5), draft=_npu_mla_draft_pool())
        decode_info = SimpleNamespace(dst_attn_tp_size=2)
        with get_context().override_server_args(attn_cp_size=1):
            for rank, expect_skip_kv in ((0, False), (1, True), (2, False), (3, True)):
                mgr = self._make_manager(
                    MooncakeKVManager,
                    prefill_args,
                    decode_args,
                    attn_tp_size=4,
                    engine_rank=rank,
                )
                mgr.attn_cp_size = 1
                skip_kv, skip_state = mgr._get_dsa_cache_transfer_skip_flags(
                    decode_info
                )
                self.assertEqual(skip_kv, expect_skip_kv, f"rank={rank}")
                self.assertFalse(skip_state, f"rank={rank}")

    def test_ring_size_with_speculative_draft_tokens_rejects_peer_mismatch(self):
        """NEXTN raises csa_ring_size when speculative_num_draft_tokens grows;
        peers with different draft-token counts have mismatched CsaRingPool
        strides inside StateType.MAMBA and are rejected on transfer (both same
        TP and heterogeneous TP)."""
        non_spec_ring = _glm_csa_ring_size(ratio=2, coff=2, num_draft_tokens=0)
        nextn_ring = _glm_csa_ring_size(ratio=2, coff=2, num_draft_tokens=6)
        self.assertEqual(non_spec_ring, 4)
        self.assertEqual(nextn_ring, 8)

        prefill_args = _register(
            _csa_pool(ring=nextn_ring, kda_heads=2), draft=_npu_mla_draft_pool()
        )
        decode_same_tp = _register(_csa_pool(request_slots=5, ring=non_spec_ring, kda_heads=2))
        with self.assertRaisesRegex(RuntimeError, "Mamba slot size mismatch"):
            _send_states(
                prefill_args,
                decode_same_tp,
                src_mamba_slot=1,
                dst_mamba_slot=2,
                src_pages=(0,),
                dst_pages=(0,),
                attn_tp_size=2,
                dst_attn_tp_size=2,
            )

        decode_diff_tp = _register(_csa_pool(request_slots=5, ring=non_spec_ring, kda_heads=4))
        with self.assertRaisesRegex(
            ValueError, "Replicated Mamba state item lengths differ"
        ):
            _send_states(
                prefill_args,
                decode_diff_tp,
                src_mamba_slot=1,
                dst_mamba_slot=2,
                src_pages=(0,),
                dst_pages=(0,),
                attn_tp_size=4,
                dst_attn_tp_size=2,
            )

    def test_dsa_seed_metadata_dim_for_glm_csa_nextn(self):
        """GLM-CSA's NEXTN draft is DSA, so index_share_for_mtp_iteration sizes
        the PD DSA seed metadata buffer when enabled, and stays 0 otherwise."""
        cfg_off = SimpleNamespace(
            architectures=["GlmCsaForConditionalGeneration"],
            index_topk=1024,
            index_kpool=1,
            index_share_for_mtp_iteration=False,
        )
        cfg_on = SimpleNamespace(
            architectures=["GlmCsaForConditionalGeneration"],
            index_topk=1024,
            index_kpool=4,
            index_share_for_mtp_iteration=True,
        )
        cfg_no_topk = SimpleNamespace(
            architectures=["GlmCsaForConditionalGeneration"],
            index_topk=None,
            index_share_for_mtp_iteration=True,
        )
        self.assertEqual(get_dsa_seed_metadata_dim(cfg_off), 0)
        self.assertEqual(get_dsa_seed_metadata_dim(cfg_on), 1027)
        self.assertEqual(get_dsa_seed_metadata_dim(cfg_no_topk), 0)


if __name__ == "__main__":
    unittest.main()
