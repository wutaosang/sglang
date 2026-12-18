# SPDX-License-Identifier: Apache-2.0
"""One batch plan per scheduler process, shared by target and draft runners."""

from bisect import bisect_left
from collections.abc import Sequence

_batch_size = 0
_capture_sizes: tuple[int, ...] = ()


def register_kda_buckets(sizes: Sequence[int]) -> None:
    global _capture_sizes
    _capture_sizes = tuple(sorted(set(sizes)))


def plan_kda_batch(counts: Sequence[int], buckets: Sequence[int] | None = None) -> int:
    """Called after DP sync, before the first draft step (also on idle ranks).

    The scheduler launches one forward at a time. The plan lives through verify
    commit and teacher extension; no device-to-host reads are needed on replay.
    """
    global _batch_size
    if buckets is None:
        buckets = _capture_sizes
    n = max(counts, default=0)
    index = bisect_left(buckets, n)
    _batch_size = buckets[index] if n and index < len(buckets) else n
    return _batch_size


def get_kda_batch_size() -> int:
    return _batch_size
