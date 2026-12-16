import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCsaVerifySnapshot(unittest.TestCase):
    def test_rollback(self):
        for accepted in ([4, 4], [0, 0], [1, 3]):
            with self.subTest(accepted=accepted):
                self.check_rollback(accepted)

    def check_rollback(self, accepted):
        pool = object.__new__(GlmCsaTokenToKVPool)

        def rings(banks, width, dtype=torch.float32):
            data = torch.arange(3 * banks * 4 * width)
            return data.reshape(3, banks, 4, width).to(dtype)

        pool.csa_ring_pool = SimpleNamespace(
            state=rings(5, 8),
            idx_state=rings(5, 4),
            raw_state=rings(5, 2, torch.bfloat16),
        )
        pool._raw_batch_rings = rings(3, 2, torch.bfloat16)
        # Two live requests in permuted slots, wrapping at different offsets,
        # followed by a padded graph lane outside the commit mask.
        pos = (torch.tensor([[3], [1], [0]]) + torch.arange(4)) % 4
        slot = (torch.tensor([[4], [2], [0]]) * 4 + pos).flatten()
        batch = (torch.arange(3)[:, None] * 4 + pos).flatten()
        views = pool._verify_ring_views()
        before = [v.clone() for v in views]
        pool.snapshot_verify_rings(slot.clone(), batch.clone())
        keep = (torch.arange(4) < torch.tensor(accepted)[:, None]).flatten()
        locations = (slot, slot, batch, slot)
        for view, rows in zip(views, locations):
            view[:, rows[:8]] = -1
        pool.restore_verify_rings(keep)
        for view, expected, rows in zip(pool._verify_ring_views(), before, locations):
            expected[:, rows[:8][keep]] = -1
            self.assertTrue(torch.equal(view, expected))
        pool.clear_verify_snapshot()
        self.assertIsNone(pool._verify_snapshot)
