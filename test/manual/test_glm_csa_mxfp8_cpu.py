"""CPU checks for Ascend weight finalization and CSA allocation accounting."""

import ast
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import Parameter

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"


def method(path, cls, name, **bindings):
    tree = ast.parse((ROOT / path).read_text())
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == cls
    )
    fn = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    fn.decorator_list = []
    ns = dict(torch=torch, Parameter=Parameter, **bindings)
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    return ns[name]


class TestGlmCsa(unittest.TestCase):
    def setUp(self):
        self.finish = method(
            "hardware_backend/npu/quantization/linear_method_npu.py",
            "NPUMXFP8LinearMethod",
            "process_weights_after_loading",
            cache_linear_bias_fp32=lambda _: None,
            F=torch.nn.functional,
        )
        self.layer = torch.nn.Module()
        self.layer.weight = Parameter(
            torch.zeros(4, 64, dtype=torch.float8_e4m3fn), False
        )
        self.layer.weight_scale_inv = Parameter(
            torch.arange(8, dtype=torch.uint8).reshape(4, 2), False
        )
        self.layer.logical_widths = [2, 2]
        self.layer._mxfp8_shards = {"weight": set(), "scale": set(), "bf16": set()}

    def test_mixed_megakda(self):
        from test_megakda_lazy_radix import load

        verify = load("verify", "srt/hardware_backend/npu/attention/megakda_verify.py")
        verify._head_group_size = lambda n: n
        verify._weight_nz_enabled = lambda: False

        def bf16(rows, cols):
            return SimpleNamespace(weight=torch.ones(rows, cols, dtype=torch.bfloat16))

        layer = SimpleNamespace(
            local_num_heads=1,
            head_dim=64,
            hidden_size=64,
            fuse_bfg=False,
            qkv_proj=SimpleNamespace(
                weight=torch.ones(192, 64).to(torch.float8_e4m3fn).t(),
                weight_scale_inv=torch.full((1, 192, 2), 128, dtype=torch.uint8),
            ),
            b_proj=bf16(1, 64),
            f_a_proj=bf16(64, 64),
            f_b_proj=bf16(64, 64),
            g_a_proj=bf16(64, 64),
            g_b_proj=bf16(64, 64),
            o_proj=bf16(64, 64),
            attn=SimpleNamespace(A_log=torch.ones(1), dt_bias=torch.ones(64)),
            o_norm=bf16(1, 64),
            qkv_conv1d=bf16(192, 4),
        )
        decoder = SimpleNamespace(_dequant_e4m3fn_to_float32=lambda t: t.float())
        with patch.dict(
            sys.modules,
            {"sglang.srt.hardware_backend.npu.quantization.dtype_utils": decoder},
        ):
            (bundle,) = verify._build_weights(layer)
        torch.testing.assert_close(
            bundle.qkv_weight, torch.full((192, 64), 2, dtype=torch.bfloat16)
        )
        self.assertIsNone(bundle.qkv_scale)

    def test_native_scale(self):
        self.layer._mxfp8_shards.update(weight={0, 1}, scale={0, 1})
        self.finish(None, self.layer)
        self.assertEqual(self.layer.weight.shape, (64, 4))
        self.assertEqual(self.layer.weight_scale_inv.shape, (1, 4, 2))
        self.assertEqual(self.layer.weight_scale_inv.flatten().tolist(), list(range(8)))

    def test_bf16(self):
        self.layer._mxfp8_shards["bf16"] = {0, 1}
        weight = torch.randn(4, 64, dtype=torch.bfloat16)
        self.layer._mxfp8_staging_bf16 = weight
        self.finish(None, self.layer)
        torch.testing.assert_close(self.layer.weight, weight)
        self.assertFalse(hasattr(self.layer, "_mxfp8_staging_bf16"))
        self.assertFalse(hasattr(self.layer, "weight_scale_inv"))

    def test_incomplete(self):
        for weights, scales, bf16 in [
            ({0, 1}, {1}, set()),
            ({0}, {0}, {1}),
            (set(), set(), {"q", "k"}),
        ]:
            self.layer._mxfp8_shards.update(weight=weights, scale=scales, bf16=bf16)
            with self.assertRaises(ValueError):
                self.finish(None, self.layer)

    def test_expert_manifest(self):
        attach = method(
            "layers/quantization/fp8.py", "Fp8Config", "set_checkpoint_tensor_names"
        )
        config = SimpleNamespace()
        key = "model.layers.1.mlp.experts.0.up_proj.weight"
        attach(config, {key})
        self.assertFalse(config._offline_expert_prefixes)
        attach(config, {key, key + "_scale_inv"})
        self.assertEqual(config._offline_expert_prefixes, {"layers.1.mlp"})
        with self.assertRaises(ValueError):
            attach(config, {key, key + "_scale", key.replace("up_proj", "down_proj")})

    def test_csa_bytes(self):
        pool = ("mem_cache/glm_csa_memory_pool.py", "GlmCsaTokenToKVPool")
        for packed, mx, dcp, expected in [
            (True, True, 1, 330),
            (False, True, 1, 392),
            (False, False, 2, 768),
        ]:
            cost = method(
                *pool,
                "glm_csa_bytes_per_token",
                DEFAULT_MX_BLOCK=32,
                indexer_p128_enabled=lambda: packed,
                mx_row_width=lambda dim, block: dim + dim // block,
            )
            self.assertEqual(
                cost(
                    head_dim=512,
                    index_head_dim=128,
                    num_layers=1,
                    element_size=2,
                    mxfp8=mx,
                    dcp_size=dcp,
                ),
                expected,
            )
        ring = method(*pool, "ring_bytes_per_slot")
        self.assertEqual(ring(512, 128, 8, 2), 8 * 2 * (4 * 4 * 640 + 2 * 2 * 512))


if __name__ == "__main__":
    unittest.main()
