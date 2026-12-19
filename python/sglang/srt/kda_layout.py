# SPDX-License-Identifier: Apache-2.0
"""Static layout shared by GLM model loading, memory planning and PD."""

from dataclasses import dataclass
from enum import Enum

import torch


class KdaCheck(Enum):
    """Sticky device flags, sampled with the result before any tokens are sent.

    aten::_assert_async can fall back to a synchronous CPU read on Ascend.
    Each captured check updates a fixed address shared by all graph buckets.
    A failing step poisons the worker, so later replays must never clear it.
    """

    DESCRIPTOR = "Invalid or stale KDA owner descriptor"
    PENDING = "KDA pending count outside verify window"
    COMMIT = "Invalid, stale or duplicate KDA verify commit"
    DECODE = "CSA decode row has no live state slot"
    WINDOW = "CSA window has invalid token pages, positions or graph capacity"
    PROPOSAL = "CSA proposal starts at the wrong prefix"
    SLOT = "CSA request has an invalid state slot"
    ACCEPT = "CSA commit changed request order, count, or accepted width"

    def require(self, pool, condition: torch.Tensor) -> None:
        state = getattr(pool, "mamba_pool", pool)
        flags = getattr(state, "kda_failures", None)
        if flags is None:
            torch._assert_async(condition, self.value)
        else:
            flags[_CHECK_INDEX[self]].logical_or_(~condition)

    @classmethod
    def validate(cls, host: torch.Tensor, detail: torch.Tensor | None = None) -> None:
        failed = [check.value for check, bad in zip(cls, host.tolist()) if bad]
        if failed:
            if detail is not None and cls.DESCRIPTOR.value in failed:
                (
                    bucket,
                    width,
                    capacity,
                    idx,
                    k,
                    gen,
                    start,
                    wire_width,
                    req,
                    u,
                    bound_req,
                    bound_prefix,
                    table_gen,
                    unique,
                    prev,
                ) = detail.tolist()
                if bucket > 0:
                    owner, row = divmod(idx, bucket)
                    if not 1 <= u <= capacity:
                        # The lookup used a clamped row for device safety.
                        bound_req = bound_prefix = gen = table_gen = prev = -1
                    failed.append(
                        f"KDA first bad descriptor: {owner=} {row=} B={bucket} T={width} "
                        f"{capacity=} {req=} {u=} {bound_req=} {start=} {bound_prefix=} "
                        f"{k=} {gen=} {table_gen=} {wire_width=} {unique=} pending={prev}"
                    )
            raise RuntimeError(", ".join(failed))


_CHECK_INDEX = {check: i for i, check in enumerate(KdaCheck)}


def validate_kda_topology(
    role: str, width: int, tp: int, attn_dp: int, ep: int, nodes: int
) -> None:
    expected = {"prefill": 1, "decode": 8}
    if (
        role not in expected
        or width != expected[role]
        or tp != attn_dp
        or tp != ep
        or nodes < 1
        or tp % (8 * nodes)
    ):
        raise ValueError(
            "KDA direct requires prefill KDA TP1 or decode KDA TP8, "
            "tp_size == attn_dp_size == ep_size and whole TP8 groups per node. "
            f"Got {role=}, {width=}, {tp=}, {attn_dp=}, {ep=}, {nodes=}."
        )


def kda_rank_groups(world_size: int, width: int) -> list[list[int]]:
    if width < 1 or world_size < 1 or world_size % width:
        raise ValueError(f"Cannot split {world_size} ranks into KDA groups of {width}")
    return [list(range(start, start + width)) for start in range(0, world_size, width)]


def kda_record_length(configured: int, tokens: int) -> int:
    """Fold-every-verify needs one complete window, rounded for ring addressing."""
    if configured <= 0 or tokens <= 0:
        raise ValueError("KDA replay length and verify width must be positive")
    return 1 << (max(configured, tokens) - 1).bit_length()


@dataclass(frozen=True)
class KdaPoolLayout:
    capacity: int
    width: int = 8

    def __post_init__(self):
        if self.capacity < 1 or self.width < 1:
            raise ValueError("KDA pool capacity and width must be positive")

    @classmethod
    def for_decode(cls, configured: int, running: int, extra: int, tracking: int):
        return cls(max(configured, (running + extra) * (1 + tracking)))

    @property
    def physical_slots(self) -> int:
        return self.width * self.capacity

    def slot(self, owner: int, local: int) -> int:
        if not 0 <= owner < self.width or not 1 <= local <= self.capacity:
            raise ValueError(f"Invalid KDA address {owner=}, {local=}, layout={self}")
        return owner * self.capacity + local
