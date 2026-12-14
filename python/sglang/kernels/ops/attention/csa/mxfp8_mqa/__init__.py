"""TileLang MXFP8 MQA logits for Ascend 950 (single-kernel contiguous & direct-paged)."""

from .api import (
    score_contiguous,
    score_paged,
    select_schedule,
)

__all__ = [
    "score_contiguous",
    "score_paged",
    "select_schedule",
]
