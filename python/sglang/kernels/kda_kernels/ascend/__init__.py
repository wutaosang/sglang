"""Fused KDA verify megakernel facade package for Ascend.

The implementation lives in sibling modules:

* ``mega_kda``            -- facility facade (coverage gate, weight prep, launch)
* ``mega_recurrent_kda``  -- the CANNBot-DSL kernel itself

Callers import the facade module, e.g.
``from sglang.kernels.kda_kernels.ascend import mega_kda``.
"""

from __future__ import annotations

from . import mega_kda

__all__ = ["mega_kda"]
