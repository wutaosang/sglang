# SPDX-License-Identifier: Apache-2.0
"""Synthetic GLM-CSA history for fake decode workers and per-request probes."""

import logging

import torch

logger = logging.getLogger(__name__)


class FakeCsaCache:
    """Keep a zero prompt in the real, statically allocated target and MTP pages."""

    def __init__(self, requests, target, draft, *, dedicated=True):
        self.requests = requests
        self.dedicated = dedicated
        # Physical TP rows. A slot enters this set only after all lanes have
        # acknowledged its RETIRE, and leaves as soon as a PROBE claims it.
        self.clean_slots: set[int] = set()
        self.buffers = {}
        self.rings = []
        self._clear_rows = {}
        for pool in (target, draft):
            if pool is None:
                continue
            buffers = self.buffers.setdefault(pool.csa_ratio, [])
            buffers.extend(pool.csa_comp_kv)
            buffers.extend(pool.csa_idx_comp_kv)
            if dedicated and (ring := getattr(pool, "csa_ring_pool", None)) is not None:
                self.rings.extend((ring.state, ring.idx_state, ring.raw_state))
        if dedicated:
            self.initialize()

    def initialize(self):
        """Start after capture or KV remap. No slot has a clean ACK yet."""
        self.clean_slots.clear()
        for ring in self.rings:
            ring[:, 0].zero_()  # reserved padding row, never leased
        self._clear_rows.clear()
        for ratio, buffers in self.buffers.items():
            for tensor in buffers:
                tensor.zero_()
            if not buffers or buffers[0].device.type != "npu":
                continue
            if any(
                t.ndim != 2
                or t.stride() != (t.size(1), 1)
                or t.device != buffers[0].device
                for t in buffers
            ):
                continue
            try:
                from sglang.srt.disaggregation.fake.clear import CsaRowClear

                self._clear_rows[ratio] = CsaRowClear(buffers)
            except Exception:
                # Only startup can fall back. A failed live scrub must never
                # reach the group ACK or return a dirty page to the allocator.
                logger.warning(
                    "Falling back to per-layer fake CSA clearing", exc_info=True
                )

    def dirty_slots(self, probes, retired):
        slots = [k for k in probes if k not in self.clean_slots]
        self.clean_slots.difference_update(probes)
        slots.extend(retired)
        return slots

    @staticmethod
    def stage(values, *, dtype, device):
        if device.type == "cpu":
            return torch.tensor(values, dtype=dtype, device=device)
        from sglang.srt.utils.device import async_h2d

        return async_h2d(values, dtype=dtype, device=device)

    def scrub(self, slots, owner, retiring):
        """Clean only exclusive rows on the dedicated worker's side stream."""
        pool = self.requests.mamba_pool
        device = pool.kda_generation.device
        if slots:
            ids = self.stage(slots, dtype=torch.long, device=device)
            cache = pool.mamba_cache
            for state in (cache.temporal, *cache.conv):
                state.index_fill_(1, ids, 0)
            # Only this owner has the corresponding target and MTP CSA rings.
            base = owner * pool.kda_owner_capacity
            local = [
                k - base for k in slots if base < k <= base + pool.kda_owner_capacity
            ]
            if local:
                local_ids = self.stage(local, dtype=torch.long, device=device)
                if self.rings:
                    for ring in self.rings:
                        ring.index_fill_(1, local_ids, 0)
                else:
                    pool.clear_slots(local_ids)
        if retiring:
            self.reset((), retiring)

    def reset(self, probes, retiring):
        table = self.requests.req_to_token
        if probes:
            # Only owner-local slots address the target and draft ring siblings.
            slots = [lease.slot for lease in probes]
            self.requests.mamba_pool.clear_slots(
                torch.tensor(slots, dtype=torch.long, device=table.device)
            )
        # A dedicated worker scrubs just the generated suffix, including
        # rejected drafts and overlap. A mixed worker must clear each probe's
        # prompt on arrival, since a real request may have owned those pages.
        requests = retiring if self.dedicated else [p.request for p in probes]
        for ratio, buffers in self.buffers.items():
            ends = []
            for req in requests:
                kv = req.kv
                start = len(req.origin_input_ids) if self.dedicated else 0
                limit = kv.kv_allocated_len if self.dedicated else kv.kv_committed_len
                # A block is addressed by its last token, even across a prompt boundary.
                first = (start // ratio + 1) * ratio - 1
                if first < limit:
                    ends.append(table[kv.req_pool_idx, first:limit:ratio])
            if ends:
                rows = torch.cat(ends).long() // ratio
                if ratio in self._clear_rows:
                    self._clear_rows[ratio](rows)
                else:
                    for tensor in buffers:
                        tensor.index_fill_(0, rows, 0)
