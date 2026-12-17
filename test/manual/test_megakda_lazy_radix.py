"""Standalone CPU smoke test. Run with TRITON_INTERPRET=1."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name)
    return module


lazy = load("lazy", "srt/hardware_backend/npu/attention/megakda_lazy.py")


def isolated(path, name, **globals_):
    tree = ast.parse((ROOT / path).read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    fn.decorator_list = []
    ns = {"STATE_PART": "state", "mambaish_config": lambda _: True, **globals_}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    return ns[name]


class TestLazy(unittest.TestCase):
    def test_reorder(self):
        pending = torch.zeros(12, dtype=torch.int32)
        pool = SimpleNamespace(megakda_lazy_pending=pending)
        lazy.commit(pool, torch.tensor([8, 0, -1]), torch.tensor([2, 6, 1]))
        indices, counts, conv = [torch.empty(8, dtype=torch.int32) for _ in range(3)]
        lazy.prepare_verify(
            pending,
            torch.tensor([0, 3, 8, -1, 8]),
            torch.tensor([0, 6, 12, 18, 18, 18]),
            indices,
            counts,
            conv,
            6,
        )
        self.assertEqual(indices.tolist(), [0, 3, 8] + [-1] * 5)
        self.assertEqual(counts.tolist(), [6, 0, 2] + [0] * 5)
        self.assertEqual(conv.tolist(), [6, 6, 2] + [6] * 5)

    def test_step_and_padding(self):
        pending = torch.zeros(6, dtype=torch.int32)
        pool = SimpleNamespace(megakda_lazy_pending=pending)
        lazy.commit(
            pool,
            torch.tensor([0, 9, 3, -1, 4]),
            torch.tensor([0, 1, 5, 1, 2]),
            from_step=True,
        )
        self.assertEqual(pending.tolist(), [1, 0, 0, 6, 3, 0])
        lazy.commit(pool, torch.tensor([0, 3]), torch.tensor([0, 2]))
        self.assertEqual(pending.tolist(), [1, 0, 0, 2, 3, 0])

    def test_verify_commit_bypasses_fold_and_track(self):
        # Execute the real dispatcher without importing the NPU runtime.
        pool = SimpleNamespace(megakda_lazy_pending=torch.zeros(6, dtype=torch.int32))
        tracks = isolated("srt/mem_cache/kv/state_storage.py", "tracks_decode_state")
        self.assertFalse(tracks(SimpleNamespace(pool=pool, own_state=None)))
        self.assertTrue(tracks(SimpleNamespace(pool=None, own_state=None)))
        dispatch = isolated(
            "srt/speculative/spec_utils.py", "commit_mamba_states_after_verify"
        )
        router = SimpleNamespace(part_view=lambda part: pool)
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=None, token_to_kv_pool=SimpleNamespace(layer_router=router)
            )
        )
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        with patch.dict(
            sys.modules,
            {"sglang.srt.hardware_backend.npu.attention.megakda_lazy": lazy},
        ):
            dispatch(
                target_worker=worker,
                batch=batch,
                accept_lens=torch.tensor([5]),
                accept_index=torch.arange(6),
                draft_token_num=6,
                state_slots=SimpleNamespace(working=torch.tensor([2])),
            )
        self.assertEqual(pool.megakda_lazy_pending.tolist(), [0, 0, 5, 0, 0, 0])

    def test_decode_slot_reuse_without_radix(self):
        state_storage = "srt/mem_cache/kv/state_storage.py"
        acquire = isolated(state_storage, "acquire", torch=torch, async_h2d=torch.tensor)
        pending = torch.tensor([2, 4, 6, 1], dtype=torch.int32)
        pool = SimpleNamespace(megakda_lazy_pending=pending, replayssm_write_pos=None)
        storage = SimpleNamespace(
            pool=pool,
            own_state=None,
            slots=SimpleNamespace(
                alloc=lambda n: torch.tensor([1]), translate=lambda x: x + 1
            ),
        )
        table = SimpleNamespace(
            enable_mamba_extra_buffer=False,
            device="cpu",
            req_index_to_mamba_index_mapping=torch.zeros(2, dtype=torch.int32),
        )
        new = SimpleNamespace(kv=SimpleNamespace(holds_mamba=False))
        live = SimpleNamespace(
            kv=SimpleNamespace(holds_mamba=True, mamba_pool_idx=torch.tensor(0))
        )

        acquire(storage, table, [new, live], [0, 1])

        self.assertEqual(pending.tolist(), [2, 4, 0, 1])
        self.assertEqual(table.req_index_to_mamba_index_mapping.tolist(), [1, 0])

    def test_cpu_retraction_restores_pending_window(self):
        memory_pool = "srt/mem_cache/memory_pool.py"
        platform = SimpleNamespace(synchronize=lambda: None)
        rings = {
            name: torch.arange(24).reshape(2, 4, 3) + i * 24
            for i, name in enumerate(
                ("replayssm_rawk", "replayssm_rawv", "replayssm_g", "replayssm_beta")
            )
        }
        cache = SimpleNamespace(
            conv=[torch.arange(32).reshape(1, 4, 8)],
            temporal=torch.arange(12).reshape(1, 4, 3),
            **rings,
        )
        pool = SimpleNamespace(
            mamba_cache=cache,
            megakda_lazy_pending=torch.tensor([0, 3, 0, 0], dtype=torch.int32),
            _slot_siblings=[],
        )
        get_rings = isolated(memory_pool, "_megakda_lazy_rings")
        pool._megakda_lazy_rings = lambda: get_rings(pool)
        save = isolated(memory_pool, "get_cpu_copy", current_platform=platform)
        restore = isolated(memory_pool, "load_cpu_copy", current_platform=platform)
        backup = save(pool, torch.tensor([1]))
        restore(pool, backup, torch.tensor([3]))

        self.assertEqual(pool.megakda_lazy_pending.tolist(), [0, 3, 0, 3])
        for tensor in [cache.conv[0], cache.temporal, *rings.values()]:
            torch.testing.assert_close(tensor[:, 3], tensor[:, 1])

    def test_verify_binding(self):
        from unittest.mock import Mock

        verify = load(
            "adapter.verify", "srt/hardware_backend/npu/attention/megakda_verify.py"
        )
        binding = load(
            "adapter.mega_kda_cce",
            "srt/hardware_backend/npu/attention/mega_kda_cce.py",
        )
        with patch.dict("os.environ", {"SGLANG_NPU_MEGAKDA_BACKEND": "cce"}):
            self.assertTrue(binding.supports_verify_tokens(6))
            self.assertFalse(binding.supports_verify_tokens(5))
        with patch.dict("os.environ", {"SGLANG_NPU_MEGAKDA_BACKEND": "obj"}):
            self.assertFalse(binding.supports_verify_tokens(0))
        verify._load_mega_backend = Mock(return_value=binding)
        verify._launch_mega = Mock(side_effect=lambda *a, **kw: kw["hidden_states"])
        for verify_tokens in (1, 4, 5, 6, 8, 9):
            with (
                self.subTest(verify_tokens=verify_tokens),
                patch.dict("os.environ", {"SGLANG_NPU_MEGAKDA_BACKEND": "obj"}),
            ):
                accepted = min(4, verify_tokens)
                other_accepted = min(2, verify_tokens)
                cache = SimpleNamespace(
                    temporal=torch.empty(5, 96, 128, 128, dtype=torch.bfloat16),
                    conv=[torch.empty(5, verify_tokens + 2, 3 * 96 * 128, dtype=torch.bfloat16)],
                    intermediate_ssm=None,
                    **{
                        key: torch.empty(5, 96, 16)
                        for key in (
                            "replayssm_rawk",
                            "replayssm_rawv",
                            "replayssm_g",
                            "replayssm_beta",
                        )
                    },
                )
                backend = SimpleNamespace(
                    state_pool=SimpleNamespace(
                        megakda_lazy_pending=torch.tensor(
                            [other_accepted, 0, 0, accepted, 0, 0],
                            dtype=torch.int32,
                        )
                    ),
                    state_layer_indices={2: 0, 4: 1},
                    state_layer_cache=lambda i: cache,
                    forward_metadata=SimpleNamespace(
                        query_start_loc=torch.arange(4) * verify_tokens,
                        mamba_cache_indices=torch.tensor([3, 1, 0]),
                    ),
                )
                batch = SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=verify_tokens))
                with patch.dict(sys.modules, {"adapter.megakda_lazy": lazy}):
                    for i in (2, 4):
                        verify.run_megakda_verify(
                            backend,
                            SimpleNamespace(layer_id=i, lower_bound=-5.0),
                            batch,
                            torch.zeros(3 * verify_tokens, 7168, dtype=torch.bfloat16),
                            [Mock(n_heads=96)],
                        )
                        args = verify._launch_mega.call_args.kwargs
                        self.assertIs(args["recurrent_state"], cache.temporal)
                        self.assertEqual(args["seq_len"], verify_tokens)
                        self.assertEqual(
                            args["num_accepted_tokens"][:3].tolist(),
                            [accepted, 0, other_accepted],
                        )
                        self.assertEqual(
                            args["conv_num_accepted_tokens"][:3].tolist(),
                            [accepted, verify_tokens, other_accepted],
                        )
                        self.assertEqual(
                            args["ssm_state_indices"].tolist(), [3, 1, 0] + [-1] * 5
                        )


if __name__ == "__main__":
    unittest.main()
