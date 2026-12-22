"""Run with TRITON_INTERPRET=1 for CPU or CSA_TEST_DEVICE=npu on Ascend."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/kernels/ops/attention"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


device = os.getenv("CSA_TEST_DEVICE", "cpu")
if device == "npu":
    import torch_npu  # noqa: F401


@pytest.mark.parametrize("dn", [1, 3, 6, 8, 16])
@pytest.mark.parametrize("shared_pages", [False, True])
def test_direct(dn, shared_pages):
    mod = load(ROOT / "page_table.py")
    width = 2051
    src = torch.arange(3 * 4104, device=device, dtype=torch.int32).view(3, -1)[:, :4099]
    src[:, 1] = -1
    src[:, 3] = -3
    src[:, 257] = -257
    meta = SimpleNamespace(
        bs=2,
        dn=dn,
        ratio=2,
        max_nblk=width,
        reqs=torch.tensor([-1, 0], device=device),
        comp_slots=None,
        block_table=None,
        block_table_q=None,
        csa_block_table=None,
        csa_block_table_q=None,
    )
    ptrs = None
    for staged in (None, torch.tensor([0, 2], device=device)):
        assert mod.try_decode_tables(
            meta, src, 2, 128, reqs=staged, shared_pages=shared_pages
        )
        slots = src[meta.reqs if staged is None else staged][
            :, (torch.arange(width, device=device) * 2 + 1).clamp_max(4098)
        ].long()
        pages = slots[:, ::128] // 256
        if shared_pages:
            assert meta.comp_slots is None
            assert meta.csa_block_table is meta.block_table
            assert meta.csa_block_table_q is meta.block_table_q
        else:
            assert torch.equal(meta.comp_slots, slots)
        if dn == 1:
            assert meta.block_table_q is meta.block_table
            assert meta.csa_block_table_q is meta.csa_block_table
        for key, expected in [
            ("block_table", pages),
            ("csa_block_table", pages if shared_pages else slots // 2),
        ]:
            assert torch.equal(getattr(meta, key), expected.int())
            assert torch.equal(
                getattr(meta, key + "_q"), expected.int().repeat_interleave(dn, 0)
            )
        now = [v.data_ptr() for v in vars(meta).values() if torch.is_tensor(v)]
        assert ptrs is None or ptrs == now
        ptrs = now
        meta.reqs.fill_(1)
        src.add_(3)
    assert not mod.try_decode_tables(meta, src, 2, 3)


@pytest.mark.parametrize("dim", [128, 512])
def test_gamma(dim):
    mod = load(ROOT / "csa/glm_csa_compressor_tilelang.py")
    comp = SimpleNamespace(norm=SimpleNamespace(weight=torch.randn(dim, device=device)))
    mod.refresh_norm_weight(comp)
    cached = mod._norm_weight(comp)
    assert torch.equal(cached, comp.norm.weight.bfloat16())
    comp.norm.weight = torch.randn(dim, device=device)
    mod.refresh_norm_weight(comp)
    assert cached.data_ptr() == mod._norm_weight(comp).data_ptr()
    assert torch.equal(cached, comp.norm.weight.bfloat16())
