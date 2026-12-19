# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side ownership of direct KDA destinations.

The scheduler is the only writer of this table. Network workers never enter a
collective. A batch of commands is announced by the existing DP vote, then
replicated and acknowledged only within the eight participants.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch
import torch.distributed as dist
from sglang.srt.kda_layout import KdaPoolLayout


def prompt_digest(ids) -> str:
    """The router shares rooms and token IDs. Batch RIDs can be generated locally."""
    return hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest()


def page_credit(prompt: int, output: int, context: int, ahead: int, page: int) -> int:
    """Upper bound in token units, including overlap's preallocated suffix."""
    tokens = min(context, prompt + output) + ahead
    return ((tokens + page - 1) // page) * page


class Action(IntEnum):
    PREPARE = 1
    COMMIT = 2
    RETIRE = 3
    PROBE = 4


@dataclass
class _Lease:
    credit: int
    request: object
    slot: int = 0
    generation: int = 0
    prepared: bool = False
    committed: bool = False
    release: Callable[[], None] | None = None


class KdaDecodeControl:
    def __init__(self, pool, group):
        self.pool = pool
        self.group = group
        self.layout = KdaPoolLayout(pool.kda_owner_capacity, group.world_size)
        self.tokens_reserved = 0
        self._next_gen = 0
        self._local: dict[int, _Lease] = {}
        self._active: dict[int, tuple[int, bool]] = {}
        self._pending: dict[int, Action] = {}
        self._out = torch.zeros((self.layout.capacity, 3), dtype=torch.int64)
        self._in = [torch.empty_like(self._out) for _ in group.ranks]

    @property
    def busy(self):
        return bool(self._active or self._local)

    @property
    def pending(self):
        return bool(self._pending)

    def reserve(self, req, credit: int):
        if id(req) in self._local or credit <= 0:
            raise RuntimeError("Duplicate or invalid KDA reservation")
        self._local[id(req)] = _Lease(credit, req)
        self.tokens_reserved += credit

    def holds(self, req):
        return id(req) in self._local

    def retiring_requests(self):
        return (
            lease.request for lease in self._local.values() if lease.release is not None
        )

    def prepare(self, req, *, probe=False, slot=None):
        lease = self._local[id(req)]
        if lease.prepared:
            return lease.slot, lease.generation
        if not lease.slot:
            self._next_gen += 1
            lease.slot = int(req.kv.mamba_pool_idx if slot is None else slot)
            self.layout.slot(self.group.rank_in_group, lease.slot)
            lease.generation = self._next_gen
            self._pending[id(req)] = Action.PROBE if probe else Action.PREPARE
        return None

    def commit(self, req) -> bool:
        lease = self._local[id(req)]
        if not lease.prepared:
            return False
        if not lease.committed:
            self._pending[id(req)] = Action.COMMIT
        return lease.committed

    def retire(self, req, release: Callable[[], None]):
        """Caller has drained the sender. Keep page, request and u until group ACK."""
        key = id(req)
        lease = self._local[key]
        if lease.release is not None:
            raise RuntimeError("Duplicate KDA retirement")
        if not lease.prepared:
            # No address was ever published and the pending prepare can be dropped.
            self._pending.pop(key, None)
            self.tokens_reserved -= self._local.pop(key).credit
            release()
            return
        lease.release = release
        self._pending[key] = Action.RETIRE

    def commands(self):
        self._out.zero_()
        for i, (key, action) in enumerate(self._pending.items()):
            lease = self._local[key]
            self._out[i, 0] = int(action)
            self._out[i, 1] = lease.slot
            self._out[i, 2] = lease.generation
        return self._out

    def apply(self, commands: torch.Tensor):
        """Validate the full epoch before changing any device-visible fields."""
        updates = {}
        reset = []
        probes = []
        for owner, row in enumerate(commands.tolist()):
            for action, slot, gen in row:
                if not action:
                    break
                k = self.layout.slot(owner, slot)
                if gen <= 0 or k in updates:
                    raise RuntimeError(f"Invalid KDA group command for {k=}, {gen=}")
                current = self._active.get(k)
                if action in (Action.PREPARE, Action.PROBE) and current is None:
                    updates[k] = (gen, False)
                    reset.append(k)
                    if action == Action.PROBE:
                        probes.append(k)
                elif action == Action.COMMIT and current == (gen, False):
                    updates[k] = (gen, True)
                elif action == Action.RETIRE and current and current[0] == gen:
                    updates[k] = None
                else:
                    raise RuntimeError(
                        f"Stale KDA lease: {action=}, {k=}, {gen=}, {current=}"
                    )
        device = self.pool.kda_generation.device
        # COMMIT only changes CPU bookkeeping. The PREPARE fence made the
        # generation visible before its remote writer received the address.
        changed = {k: v for k, v in updates.items() if not v or not v[1]}
        if changed:
            indices = torch.tensor(list(changed), dtype=torch.long, device=device)
            gens = torch.tensor(
                [v[0] if v else 0 for v in changed.values()],
                dtype=torch.long,
                device=device,
            )
            self.pool.kda_generation.index_copy_(0, indices, gens)
        # A stale request table row must not be able to adopt a new generation
        # simply by looking up whatever currently occupies its old slot.
        bindings = {}
        for key, action in self._pending.items():
            lease = self._local[key]
            if action in (Action.PREPARE, Action.PROBE):
                req = lease.request
                bindings[lease.slot] = (
                    req.kv.req_pool_idx,
                    lease.generation,
                    len(req.origin_input_ids),
                )
            elif action == Action.RETIRE:
                bindings[lease.slot] = (0, 0, 0)
        if bindings:
            u = torch.tensor(list(bindings), dtype=torch.long, device=device)
            data = torch.tensor(
                list(bindings.values()), dtype=torch.long, device=device
            )
            self.pool.kda_owner_binding.index_copy_(1, u, data.T.contiguous())
        if reset and self.pool.megakda_lazy_pending is not None:
            indices = torch.tensor(reset, dtype=torch.long, device=device)
            self.pool.megakda_lazy_pending.index_fill_(0, indices, 0)
        if probes:
            # Internal health probes have no PD sender. Isolate and initialize
            # their newly allocated slots before the first model read.
            indices = torch.tensor(probes, dtype=torch.long, device=device)
            cache = self.pool.mamba_cache
            for tensor in [cache.temporal, *cache.conv]:
                tensor.index_fill_(1, indices, 0)
        for k, value in updates.items():
            if value is None:
                del self._active[k]
            else:
                self._active[k] = value

    def complete(self):
        pending, self._pending = self._pending, {}
        for key, action in pending.items():
            lease = self._local[key]
            if action == Action.RETIRE:
                self.tokens_reserved -= self._local.pop(key).credit
                lease.release()
            elif action == Action.COMMIT:
                lease.committed = True
            else:
                lease.prepared = True

    def advance(self, votes, device_module, forward_stream):
        if not any(votes[r] for r in self.group.ranks):
            return
        group = self.group.cpu_group
        dist.all_gather(self._in, self.commands(), group=group)
        commands = torch.stack(self._in)
        # A RETIRE can follow an EOS with one redundant forward already queued.
        # Stop every head lane before the owner can recycle the page and slot.
        if (commands[:, :, 0] == Action.RETIRE).any():
            device_module.current_stream().wait_stream(forward_stream)
        self.apply(commands)
        actions = commands[:, :, 0]
        if ((actions != 0) & (actions != Action.COMMIT)).any():
            fence = device_module.Event()
            fence.record()
            fence.synchronize()
            dist.barrier(group=group)
        self.complete()
