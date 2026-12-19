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


# Bits in the existing DP vote. A rank may have new work while the previous
# command batch is still waiting for its slowest head shard.
_QUEUED = 1
_WAITING = 2
_READY = 4


@dataclass
class _FakeEpoch:
    actions: dict[int, Action]
    gather: dist.Work | None
    fence: object = None
    retired: tuple[int, ...] = ()


class KdaDecodeControl:
    def __init__(self, pool, group):
        self.pool = pool
        self.fake_csa = None
        self.group = group
        self.layout = KdaPoolLayout(pool.kda_owner_capacity, group.world_size)
        self.tokens_reserved = 0
        self._next_gen = 0
        self._local: dict[int, _Lease] = {}
        self._active: dict[int, tuple[int, bool]] = {}
        self._pending: dict[int, Action] = {}
        self._epoch: _FakeEpoch | None = None
        self._cleanup_stream = None
        self._out = torch.zeros((self.layout.capacity, 3), dtype=torch.int64)
        self._in = [torch.empty_like(self._out) for _ in group.ranks]

    @property
    def busy(self):
        return self._epoch is not None or bool(self._active or self._local)

    @property
    def pending(self):
        return bool(self._pending) or self._epoch is not None

    def poll(self, device_module, forward_stream) -> int:
        """Progress the previous fake submission before this step's DP sync."""
        vote = _QUEUED if self._pending else 0
        epoch = self._epoch
        if epoch is None:
            return vote
        if epoch.gather is not None:
            if not epoch.gather.is_completed():
                return vote | _WAITING
            epoch.gather.wait()  # already complete, propagate Gloo errors
            epoch.gather = None
            commands = torch.stack(self._in)
            actions = commands[:, :, 0]
            if ((actions != 0) & (actions != Action.COMMIT)).any():
                self._enqueue_cleanup(commands, device_module, forward_stream)
            else:
                self.apply(commands)  # COMMIT is CPU-only
        if epoch.fence is not None and not epoch.fence.query():
            return vote | _WAITING
        return vote | _READY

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
        if lease.release is not None:
            return None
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
        if lease.release is not None or not lease.prepared:
            return False
        if not lease.committed and (
            self._epoch is None or id(req) not in self._epoch.actions
        ):
            self._pending[id(req)] = Action.COMMIT
        return lease.committed

    def retire(self, req, release: Callable[[], None]):
        """Caller has drained the sender. Keep page, request and u until group ACK."""
        key = id(req)
        lease = self._local[key]
        if lease.release is not None:
            raise RuntimeError("Duplicate KDA retirement")
        submitted = self._epoch is not None and key in self._epoch.actions
        if not lease.prepared and not submitted:
            # Only an unsent prepare can be dropped. An in-flight PROBE still
            # owns its pages and has to be followed by a distinct RETIRE.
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

    def apply(self, commands: torch.Tensor) -> tuple[list[_Lease], list[int]]:
        """Validate the epoch, then return local probes and physical reset rows."""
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
        epoch = self._epoch
        stage = torch.tensor
        if epoch is not None:
            if len(reset) != len(probes):
                raise RuntimeError("A dedicated fake KDA group received a PD prepare")
            stage = self.fake_csa.stage
            epoch.retired = tuple(k for k, value in updates.items() if value is None)
            # Clean returned slots already contain a zero ReplaySSM count.
            reset = self.fake_csa.dirty_slots(probes, epoch.retired)
        # COMMIT only changes CPU bookkeeping. The PREPARE fence made the
        # generation visible before its remote writer received the address.
        changed = {k: v for k, v in updates.items() if not v or not v[1]}
        if changed:
            indices = stage(list(changed), dtype=torch.long, device=device)
            gens = stage(
                [v[0] if v else 0 for v in changed.values()],
                dtype=torch.long,
                device=device,
            )
            self.pool.kda_generation.index_copy_(0, indices, gens)
        # A stale request table row must not be able to adopt a new generation
        # simply by looking up whatever currently occupies its old slot.
        bindings = {}
        local_probes = []
        local = self._pending if epoch is None else epoch.actions
        for key, action in local.items():
            lease = self._local[key]
            if action in (Action.PREPARE, Action.PROBE):
                req = lease.request
                if action == Action.PROBE:
                    local_probes.append(lease)
                    # A resumed probe also owns KV for all but the last output.
                    prefix = req.kv.kv_committed_len
                else:
                    prefix = len(req.origin_input_ids)
                bindings[lease.slot] = (
                    req.kv.req_pool_idx,
                    lease.generation,
                    prefix,
                )
            elif action == Action.RETIRE:
                bindings[lease.slot] = (0, 0, 0)
        if bindings:
            u = stage(list(bindings), dtype=torch.long, device=device)
            data = stage(list(bindings.values()), dtype=torch.long, device=device)
            self.pool.kda_owner_binding.index_copy_(1, u, data.T.contiguous())
        if reset and self.pool.megakda_lazy_pending is not None:
            indices = stage(reset, dtype=torch.long, device=device)
            self.pool.megakda_lazy_pending.index_fill_(0, indices, 0)
        if epoch is None and probes:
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
        return local_probes, reset

    def complete(self):
        if self._epoch is None:
            pending, self._pending = self._pending, {}
        else:
            pending = self._epoch.actions
            self.fake_csa.clean_slots.update(self._epoch.retired)
            self._epoch = None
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
        if self.fake_csa is not None and self.fake_csa.dedicated:
            self._advance_fake(votes)
            return
        group = self.group.cpu_group
        dist.all_gather(self._in, self.commands(), group=group)
        commands = torch.stack(self._in)
        # A RETIRE can follow an EOS with one redundant forward already queued.
        # Stop every head lane before the owner can recycle the page and slot.
        if (commands[:, :, 0] == Action.RETIRE).any():
            device_module.current_stream().wait_stream(forward_stream)
        local_probes, _ = self.apply(commands)
        actions = commands[:, :, 0]
        if ((actions != 0) & (actions != Action.COMMIT)).any():
            if self.fake_csa is not None and local_probes:
                # Mixed real/probe workers retain the PD publication fence.
                current = device_module.current_stream()
                forward_stream.wait_stream(current)
                with device_module.stream(forward_stream):
                    self.fake_csa.reset(local_probes, ())
                current.wait_stream(forward_stream)
            fence = device_module.Event()
            fence.record()
            fence.synchronize()
            dist.barrier(group=group)
        self.complete()

    def _advance_fake(self, votes):
        # Use only gathered votes to advance a phase. Re-querying a local
        # event here could let two lanes start different collectives.
        ranks = self.group.ranks
        if self._epoch is not None:
            if not all(votes[r] & _READY for r in ranks):
                return
            self.complete()
        if any(votes[r] & _QUEUED for r in ranks):
            # Exactly one outstanding gather owns _out/_in. Requests arriving
            # or aborting after submission belong to the next command batch.
            work = dist.all_gather(
                self._in, self.commands(), group=self.group.cpu_group, async_op=True
            )
            self._epoch = _FakeEpoch(self._pending, work)
            self._pending = {}

    def drain_for_pause(self, device_module, forward_stream):
        """Finish issued retirements before a coordinated pause stops DP votes."""
        # Every rank in this TP8 group participates, even an idle owner. Poll
        # only control work: a paused running request keeps its active lease.
        votes = torch.empty(self.group.world_size, dtype=torch.int64)
        while True:
            local = torch.tensor([self.poll(device_module, forward_stream)])
            dist.all_gather_into_tensor(votes, local, group=self.group.cpu_group)
            if not votes.any():
                return
            self._advance_fake(dict(zip(self.group.ranks, votes.tolist())))

    def _enqueue_cleanup(self, commands, device_module, forward_stream):
        if self._cleanup_stream is None:
            self._cleanup_stream = device_module.Stream()
        # Keep generation/binding and the pending counts ordered with graph
        # writes (including overlap's last redundant verify) on the same stream.
        with device_module.stream(forward_stream):
            _, slots = self.apply(commands)
        stream = self._cleanup_stream
        stream.wait_stream(forward_stream)
        stream.wait_stream(device_module.current_stream())
        with device_module.stream(stream):
            retiring = [
                self._local[key].request
                for key, action in self._epoch.actions.items()
                if action == Action.RETIRE
            ]
            self.fake_csa.scrub(slots, self.group.rank_in_group, retiring)
            self._epoch.fence = device_module.Event()
            self._epoch.fence.record()
