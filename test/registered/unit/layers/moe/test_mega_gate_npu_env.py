"""Unit tests for the Ascend MegaGate switch: SGLANG_NPU_ENABLE_MEGA_GATE in
should_use_mega_gate(). No server, no model loading, no device."""

import sys
import types
import unittest
from contextlib import ExitStack
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.layers.moe import mega_gate

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNpuMegaGateSwitch(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.field = envs.SGLANG_NPU_ENABLE_MEGA_GATE
        self.field.clear()
        self.addCleanup(self.field.clear)

    def use_mega_gate(self, on, mode="decode", supported=True, rows=2):
        """should_use_mega_gate() on Ascend: a bf16 batch of `rows` tokens in forward mode
        `mode` (the name of a ForwardMode member, in lower case), through a MoE layer the
        fused gate serves or not."""
        forward_batch = types.SimpleNamespace(forward_mode=ForwardMode[mode.upper()])
        moe = types.SimpleNamespace(mega_gate_supported=supported)
        hidden_states = torch.zeros(rows, 8, dtype=torch.bfloat16)
        with ExitStack() as stack:
            stack.enter_context(self.field.override(on))
            stack.enter_context(mock.patch.object(mega_gate, "_is_npu", True))
            stack.enter_context(
                mock.patch.object(
                    mega_gate,
                    "get_forward",
                    lambda: types.SimpleNamespace(sp_active=False),
                )
            )
            stack.enter_context(
                mock.patch.object(mega_gate, "_check_npu_deep_gemm", lambda: None)
            )
            return mega_gate.should_use_mega_gate(moe, hidden_states, forward_batch)

    def test_registered_and_off_by_default(self):
        self.assertIs(self.field.get(), False)

    def test_switch_decides_for_routed_modes(self):
        for mode in ("extend", "mixed", "decode", "target_verify", "draft_extend_v2"):
            self.assertFalse(self.use_mega_gate(False, mode=mode), mode)
            self.assertTrue(self.use_mega_gate(True, mode=mode), mode)

    def test_empty_batch_keeps_the_regular_router(self):
        self.assertFalse(self.use_mega_gate(True, rows=0))

    def test_unsupported_draft_and_idle_keep_the_regular_router(self):
        for mode in ("draft_extend_v2", "idle"):
            self.assertFalse(self.use_mega_gate(True, mode=mode, supported=False))

    def test_draft_extend_masks_rejected_and_padded_rows(self):
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=3,
            input_ids=torch.arange(12),
            req_pool_indices=torch.tensor([1, 0, 3]),
            spec_info=types.SimpleNamespace(num_accept_tokens=torch.tensor([2, 4, 3])),
        )
        with mock.patch.object(mega_gate, "_is_npu", True):
            valid, _ = mega_gate._gate_row_masks(
                None, 12, torch.tensor([10]), None, torch.device("cpu"), batch
            )
            self.assertEqual(valid.nonzero().flatten().tolist(), [0, 1, 8, 9])
            batch.kda_valid_rows = torch.ones(12, dtype=torch.bool)
            owner, _ = mega_gate._gate_row_masks(
                None, 12, None, None, torch.device("cpu"), batch
            )
            self.assertIs(owner, batch.kda_valid_rows)

    def test_on_for_an_unserved_moe_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "SGLANG_NPU_ENABLE_MEGA_GATE"):
            self.use_mega_gate(True, supported=False)

    def test_on_without_a_deep_gemm_build_is_an_error(self):
        mega_gate._check_npu_deep_gemm.cache_clear()
        with mock.patch.dict(sys.modules, {"deep_gemm": None}):
            with self.assertRaisesRegex(ImportError, "SGLANG_DEEPGEMM_PATH"):
                mega_gate._check_npu_deep_gemm()


if __name__ == "__main__":
    unittest.main()
