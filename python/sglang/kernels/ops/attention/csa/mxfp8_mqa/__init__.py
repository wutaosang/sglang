"""TileLang MXFP8 MQA logits for Ascend 950 (single-kernel direct-paged)."""

from .api import (
    DECODE_MAX_Q,
    DECODE_MEMBOUND_MAX_Q,
    DECODE_MIN_Q,
    score_paged,
    select_schedule,
)

__all__ = [
    "DECODE_MIN_Q",
    "DECODE_MEMBOUND_MAX_Q",
    "DECODE_MAX_Q",
    "score_paged",
    "select_schedule",
]
