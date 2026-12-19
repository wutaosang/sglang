"""Versioned registration, room ownership and drain evidence for direct KDA."""

from __future__ import annotations

import threading
from collections import OrderedDict
from uuid import uuid4

import msgspec
from sglang.srt.disaggregation.mooncake.kda_direct import (
    VERSION,
    Ack,
    Manifest,
    Peer,
    Plan,
    Receipt,
    Registration,
    Route,
    Transfer,
    digest,
    require,
)
from sglang.srt.disaggregation.utils import ABORT_REASON_DECODE

_RECENT_LIMIT = 1024


def _slot(route):
    return route.manifest_id, route.owner, route.u


def _remember(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > _RECENT_LIMIT:
        cache.popitem(last=False)


class DecodeControl:
    def __init__(self, group):
        group.validate()
        self.group = group
        self.identity = group.identity
        self.lock = threading.RLock()
        self.pending = {}
        self.announced = set()
        self.acks = {}
        self.routes = {}
        self.receipts = {}
        self.drains = set()
        self.high_water = {}
        self.slots = {}

    @classmethod
    def gather(cls, coordinator, session, layout):
        lane = coordinator.rank_in_group
        local = Peer(
            lane,
            coordinator.ranks[lane],
            session,
            uuid4().hex,
            layout.capacity,
            layout.shards,
        )
        peers = tuple(coordinator.all_gather_object(local))
        require(
            [p.rank for p in peers] == list(coordinator.ranks), "incorrect group order"
        )
        return cls(Manifest(VERSION, peers, layout, lane))

    def registration(self, endpoint, rank):
        with self.lock:
            key = (endpoint, rank)
            if key not in self.pending:
                self.pending[key] = uuid4().hex
            return Registration(self.pending[key], self.group)

    def claim_registration(self, nonce):
        # Concurrent preallocators can miss the connection cache together.
        # Exactly one sends the directory, the others await the same ACK.
        with self.lock:
            if nonce in self.announced:
                return False
            self.announced.add(nonce)
            return True

    def invalidate(self, endpoint, rank, nonce):
        with self.lock:
            if nonce and self.pending.get((endpoint, rank)) == nonce:
                self.announced.discard(nonce)
                del self.pending[(endpoint, rank)]
                self.acks.pop(nonce, None)

    def invalidate_nonces(self, nonces):
        """Evict only registrations belonging to the failed cached connections."""
        with self.lock:
            for (endpoint, rank), nonce in list(self.pending.items()):
                if nonce in nonces:
                    self.invalidate(endpoint, rank, nonce)

    def accept(self, ack: Ack):
        with self.lock:
            require(
                ack.nonce
                and self.pending.get((ack.endpoint, ack.dp_rank)) == ack.nonce
                and ack.prefill_instance
                and ack.manifest_id == self.identity,
                "unmatched registration ACK",
            )
            require(
                self.acks.setdefault(ack.nonce, ack) == ack,
                "conflicting registration ACK",
            )

    def ready(self, nonce):
        with self.lock:
            ack = self.acks.get(nonce)
            if ack:
                require(not ack.error, ack.error)
            return ack is not None

    def prepare(self, nonce, room, request_key, prefix, u, generation):
        with self.lock:
            ack = self.acks.get(nonce)
            require(ack and not ack.error, "missing registration ACK")
            owner = self.group.owner
            return Route(
                room,
                request_key,
                prefix,
                ack.dp_rank,
                ack.endpoint,
                ack.prefill_instance,
                self.identity,
                self.group.peers[owner].session,
                owner,
                u,
                owner * self.group.layout.capacity + u,
                generation,
                uuid4().hex,
                (prefix + 255) // 256,
                -1,
            )

    def publish(self, prepared, pages, u, aux):
        route = msgspec.structs.replace(prepared, aux=aux)
        route.validate(self.group, self.identity)
        require(
            route.u == u and len(pages) == route.page_count == len(set(pages)),
            "held destination changed or incomplete",
        )
        for page in pages:
            for r in self.group.layout.pages:
                r.offset(page)
        with self.lock:
            # A heartbeat failure can revoke an ACK between PREPARE and publish.
            nonce = self.pending.get((route.endpoint, route.dp_rank))
            ack = self.acks.get(nonce)
            require(
                ack
                and not ack.error
                and ack.prefill_instance == route.prefill_instance,
                "stale prefill registration",
            )
            key = _slot(route)
            require(route.room not in self.routes, "room already published")
            require(
                key not in self.slots
                and route.generation > self.high_water.get(key, 0),
                "destination slot busy or generation expired",
            )
            self.high_water[key] = route.generation
            self.slots[key] = route
            self.routes[route.room] = route
        return route

    def finish(self, receipt: Receipt):
        route = receipt.route
        with self.lock:
            if self.routes.get(route.room) != route or route.room in self.receipts:
                return False
            if not receipt.success and not receipt.error:
                return False
            self.receipts[route.room] = receipt
            if receipt.success:
                self.drains.add(route)
            return True

    def note_drained(self, route):
        with self.lock:
            if self.routes.get(route.room) == route:
                self.drains.add(route)

    def safe(self, route):
        with self.lock:
            return route is None or route in self.drains

    def release(self, route):
        if route is not None:
            with self.lock:
                if route in self.drains and self.routes.get(route.room) == route:
                    del self.slots[_slot(route)]
                    self.routes.pop(route.room, None)
                    self.receipts.pop(route.room, None)
                    self.drains.discard(route)


class PrefillControl:
    def __init__(self, transport, layout, endpoint, rank):
        layout.validate(1)
        self.transport = transport
        self.layout = layout
        self.endpoint = endpoint
        self.rank = rank
        self.instance = uuid4().hex
        self.lock = threading.RLock()
        self.plans = {}
        self.sessions = {}
        self.owner_layouts = {}
        self.directories = {}
        self.revoked = set()
        self.senders = {}
        self.live = {}
        self.aborted = set()
        # Room numbers can be reused. Only a slot's generation fences writes;
        # the bounded caches accelerate retries and early sender failures.
        self.high_water = {}
        self.slots = {}
        self.retired = OrderedDict()
        self.closed_senders = OrderedDict()
        self.quarantined = {}
        self.callbacks = {}
        self.notified = set()

    def register(self, registration, session, *, on_revoke=None):
        group = registration.manifest
        identity = group.identity
        plan = self.plans.get(identity) or Plan(self.transport, self.layout, group)
        require(group.peers[group.owner].session == session, "owner session mismatch")
        with self.lock:
            # Reordering lanes or changing RPC ports does not change group
            # membership. A session must never expose its slots to two groups.
            members = tuple(
                sorted((p.rank, p.session.rsplit(":", 1)[0]) for p in group.peers)
            )
            for peer in group.peers:
                binding = (peer, members)
                require(
                    self.sessions.get(peer.session, binding) == binding,
                    "engine registration or group membership changed",
                )
            require(
                self.owner_layouts.get(session, group.layout) == group.layout,
                "owner registration changed",
            )
            require(plan.directory not in self.revoked, "retired group registration")
            old = self.directories.get(members)
            if old is not None and old != plan.directory:
                self.revoked.add(old)
                old_transfers = [
                    x for x in self.live.values() if x.plan.directory == old
                ]
                for x in old_transfers:
                    x.cancel("decode registration changed")
                    if on_revoke is not None and not x.receipt.success:
                        on_revoke(x)
                require(
                    all(x.drained for x in old_transfers),
                    "old registration still has live or uncertain writes",
                )
            self.directories[members] = plan.directory
            self.plans[identity] = plan
            self.owner_layouts[session] = group.layout
            for peer in group.peers:
                self.sessions[peer.session] = (peer, members)
        return Ack(
            registration.nonce, identity, self.endpoint, self.instance, self.rank
        )

    def bind(self, room, request_key, prefix):
        with self.lock:
            require(
                room > 0 and room not in self.senders and room not in self.quarantined,
                "duplicate sender room",
            )
            transfer = self.live.get(room)
            if transfer:
                require(
                    not transfer.receipt
                    and (transfer.route.request_key, transfer.route.prefix)
                    == (request_key, prefix),
                    "sender request or prompt length mismatch",
                )
            self.closed_senders.pop(room, None)
            self.senders[room] = (request_key, prefix)
            return transfer

    def _match(self, route):
        require(
            self.senders[route.room] == (route.request_key, route.prefix),
            "sender request or prompt length mismatch",
        )

    def _check(self, route):
        require(
            (route.endpoint, route.prefill_instance, route.dp_rank)
            == (self.endpoint, self.instance, self.rank),
            "wrong prefill endpoint or epoch",
        )
        plan = self.plans.get(route.manifest_id)
        require(plan is not None, "unknown manifest")
        route.validate(plan.group, plan.identity)
        return plan

    def open(self, route, pages, max_ranges):
        with self.lock:
            plan = self._check(route)
            require(plan.directory not in self.revoked, "registration is retired")
            room = route.room
            require(
                self.closed_senders.get(room) != (route.request_key, route.prefix)
                and room not in self.quarantined
                and route not in self.aborted,
                "closed room or lease",
            )
            if room in self.senders:
                self._match(route)
            existing = self.live.get(room)
            if existing:
                require(
                    existing.route == route and existing.pages == pages,
                    "conflicting route",
                )
                return existing
            key = _slot(route)
            previous = self.slots.get(key)
            require(
                route.generation > self.high_water.get(key, 0)
                and (previous is None or previous.drained),
                "destination slot busy or generation expired",
            )
            transfer = Transfer(plan, route, pages, max_ranges)
            self.high_water[key] = route.generation
            self.slots[key] = transfer
            self.live[room] = transfer
            return transfer

    def writer(self, room):
        """Resolve a queued send while holding the control lock."""
        x = self.live.get(room)
        if (
            x is None
            or x.receipt is not None
            or x.plan.directory in self.revoked
            or self.slots.get(_slot(x.route)) is not x
            or self.senders.get(room) != (x.route.request_key, x.route.prefix)
        ):
            return None
        return x

    def abort(self, route):
        """A delayed route cannot reopen a cancelled lease, even before bind."""
        with self.lock:
            self._check(route)
            key = _slot(route)
            # Seal even a never-opened lease before sending DRAINED. A stale
            # ABORT must neither cancel a new occupant nor reopen after eviction.
            self.high_water[key] = max(self.high_water.get(key, 0), route.generation)
            x = self.live.get(route.room)
            if x is None or x.route != route:
                other = self.slots.get(key)
                return (
                    other is None
                    or other.route.generation > route.generation
                    or other.drained
                )
            x.cancel(ABORT_REASON_DECODE)
            if not x.drained:
                self.aborted.add(route)
                return False
            if route.room not in self.senders and route.room not in self.quarantined:
                self.retire(route.room)
            return True

    def reap(self):
        """Return drained aborted requests on the scheduler thread only."""
        if not self.quarantined:
            return
        ready = []
        with self.lock:
            for room in list(self.quarantined):
                transfer = self.live.get(room)
                if transfer is not None and not transfer.drained:
                    continue
                self.retire(room)
                ready.extend(self.callbacks.pop(room, {}).values())
                del self.quarantined[room]
        for release in ready:
            release()

    def retire(self, room):
        with self.lock:
            sender = self.senders.pop(room, None)
            x = self.live.get(room)
            if x is None and sender is not None:
                _remember(self.closed_senders, room, sender)
            if x is not None:
                x.cancel("sender cleared")
                if not x.drained:
                    # DMA can finish after clear() but before either allocator
                    # installs a release callback. Reap that room as well.
                    self.quarantined.setdefault(room, None)
                    return
                # Only a compact receipt and destination digest survive; exact
                # retries replay it without re-entering the transfer queue.
                _remember(self.retired, x.route, (x.receipt, digest(x.pages)))
                key = _slot(x.route)
                if self.slots.get(key) is x:
                    del self.slots[key]
                self.aborted.discard(x.route)
                self.notified.discard(x.route)
                del self.live[room]
