"""GLM-CSA TP1 -> TP8 direct Mooncake transfers.

The registration only exposes other lanes' KDA keys. A transfer binds one
immutable registration and one route through the last write and its receipt.
Only the queue worker starts writes. The control thread can close the gate
between any two batches, but cannot produce a drain ACK while a write is live.
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
import time

import msgspec
import numpy as np
from sglang.srt.disaggregation.mooncake.buffers import (
    BufferKind,
    MooncakeBufferKey,
    copy_ranges,
)
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import compute_mamba_state_slice_byte_blocks
from sglang.srt.environ import envs

VERSION = "kda_direct_v1"
REGISTERED = b"KDA_REGISTERED_V1"
ABORT = b"KDA_ABORT_V1"
DRAINED = b"KDA_DRAINED_V1"
RESULT = b"KDA_RESULT_V1"
RINGS = ("glm_csa_ring", "glm_csa_index_ring", "glm_csa_raw_ring")
LANES = 8
COMPLETE = (1 << LANES) - 1
MAX_BATCH_BYTES = 256 << 20


def require(condition, message):
    if not condition:
        raise ValueError(f"{VERSION}: {message}")


def digest(payload):
    return hashlib.sha256(msgspec.msgpack.encode(payload)).hexdigest()


class Region(msgspec.Struct, frozen=True):
    base: int
    size: int
    stride: int

    def validate(self):
        require(
            0 < self.stride <= self.size
            and 0 < self.base
            and self.base + self.size <= 1 << 64,
            "invalid registered byte span",
        )

    def offset(self, row):
        require(0 <= row < self.size // self.stride, "row exceeds registration")
        return row * self.stride


class Entry(msgspec.Struct, frozen=True):
    sub: int
    role: str
    field: str
    layer: int
    base: int
    size: int
    stride: int
    dtype: str
    shape: tuple[int, ...]
    axis: int
    groups: tuple[int, ...]

    @property
    def key(self):
        return MooncakeBufferKey(BufferKind.STATE, 0, self.sub)

    @property
    def name(self):
        return self.role, self.field, self.layer

    def validate(self, tp, capacity):
        Region(self.base, self.size, self.stride).validate()
        require(
            self.layer >= 0 and self.sub >= 0 and all(n > 0 for n in self.shape),
            "bad entry",
        )
        width = {"torch.bfloat16": 2, "torch.float32": 4}.get(self.dtype)
        require(
            width and self.stride == math.prod(self.shape) * width,
            "dtype/stride mismatch",
        )
        kda = self.field in ("temporal", "conv")
        rows = capacity * (tp if kda else 1) + 1
        require(self.size == rows * self.stride, "wrong slot capacity")
        if kda:
            require(
                self.role == "target" and self.dtype == "torch.bfloat16",
                "bad KDA role/dtype",
            )
            if self.field == "temporal":
                require(
                    self.shape == (96 // tp, 128, 128)
                    and self.axis == 0
                    and not self.groups,
                    "bad temporal shape",
                )
            else:
                require(
                    self.axis == 1
                    and len(self.shape) == 2
                    and self.shape[0] >= 3
                    and self.shape[1] == 36864 // tp
                    and self.groups == (12288,) * 3,
                    "bad Conv Q/K/V layout",
                )
        else:
            require(
                self.role in ("target", "draft")
                and self.field in RINGS
                and self.axis == -1
                and len(self.shape) == 2
                and not self.groups,
                "invalid replicated field",
            )


class Layout(msgspec.Struct, frozen=True):
    capacity: int
    state: tuple[Entry, ...]
    pages: tuple[Region, ...]
    layers: tuple[int, ...]
    draft_count: int
    aux: tuple[Region, ...]

    def validate(self, tp):
        require(
            sys.byteorder == "little" and self.capacity > 0,
            "expected little-endian static pool",
        )
        require(
            len(self.pages) == len(self.layers) > 0 and self.aux, "missing pages or AUX"
        )
        require(0 <= self.draft_count < len(self.pages), "invalid draft count")
        for r in (*self.pages, *self.aux):
            r.validate()
        require(
            {e.sub for e in self.state} == set(range(len(self.state))),
            "incomplete state keys",
        )
        fields = {}
        for i, e in enumerate(self.state):
            e.validate(tp, self.capacity)
            require(e.sub == i, "renumbered state key")
            names = fields.setdefault((e.role, e.layer), set())
            require(e.field not in names, "duplicate state field")
            names.add(e.field)
        require(
            len({e.shape[0] for e in self.state if e.field == "conv"}) == 1,
            "missing KDA layers or inconsistent Conv windows",
        )
        for names in fields.values():
            require(
                names == set(RINGS) or names == {"conv", "temporal"},
                "incomplete fields for layer",
            )
        split = len(self.layers) - self.draft_count
        for role, ids in (
            ("target", self.layers[:split]),
            ("draft", self.layers[split:]),
        ):
            half = len(ids) // 2
            ring_ids = {
                l for (r, l), names in fields.items() if r == role and RINGS[0] in names
            }
            require(
                ids[:half] == ids[half:]
                and len(set(ids)) == half == len(ring_ids)
                and (role == "draft" or set(ids) == ring_ids),
                "CSA page/ring layers differ",
            )
        # The same buffer cannot be exposed under two roles or field names.
        spans = sorted(
            (r.base, r.base + r.size) for r in (*self.pages, *self.aux, *self.state)
        )
        require(
            all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
            "overlapping registrations",
        )

    @property
    def shards(self):
        return tuple(e for e in self.state if e.axis >= 0)

    @property
    def window(self):
        return next(e.shape[0] for e in self.state if e.field == "conv")


def local_layout(args, pool, draft):
    """Bind semantic names to the exact registered views, including draft layer 0."""
    require(
        args.state_types == ["mamba"], "only a single static MAMBA entry is supported"
    )
    entries = []
    draft_ring = getattr(draft, "csa_ring_pool", None)
    draft_ptrs = (
        {t.data_ptr() for _, t, _, _ in draft_ring.iter_transfer_state_entries()}
        if draft_ring
        else set()
    )
    metadata = zip(
        pool._iter_transfer_state_entries(),
        args.state_data_ptrs[0],
        args.state_data_lens[0],
        args.state_item_lens[0],
        args.state_layer_ids[0],
        args.state_dim_per_tensor[0],
        args.state_slice_outer_counts[0],
        args.state_conv_shard_groups[0],
        strict=True,
    )
    for sub, (
        (field, t, axis, layer),
        ptr,
        size,
        stride,
        lid,
        dim,
        outer,
        groups,
    ) in enumerate(metadata):
        shape = tuple(t.shape[1:])
        require(
            t.is_contiguous()
            and t.data_ptr() == ptr
            and t.nbytes == size
            and t.stride(0) * t.element_size() == stride
            and layer == lid
            and dim == (shape[axis] if axis is not None else 0)
            and outer == (math.prod(shape[:axis]) if axis is not None else 1),
            "state registration and tensor disagree",
        )
        entries.append(
            Entry(
                sub,
                "draft" if ptr in draft_ptrs else "target",
                field,
                layer,
                ptr,
                size,
                stride,
                str(t.dtype),
                shape,
                -1 if axis is None else axis,
                tuple(groups or ()),
            )
        )

    def regions(ptrs, lens, items):
        return tuple(Region(*r) for r in zip(ptrs, lens, items, strict=True))

    return Layout(
        pool.size,
        tuple(entries),
        regions(args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens),
        tuple(args.kv_layer_ids),
        args.num_draft_entries,
        regions(args.aux_data_ptrs, args.aux_data_lens, args.aux_item_lens),
    )


class Peer(msgspec.Struct, frozen=True):
    lane: int
    rank: int
    session: str
    epoch: str
    capacity: int
    entries: tuple[Entry, ...]


class Manifest(msgspec.Struct, frozen=True):
    version: str
    peers: tuple[Peer, ...]
    layout: Layout
    owner: int

    @property
    def identity(self):
        # Includes every registration generation plus the owner's entire layout.
        return digest(self)

    def validate(self):
        require(
            self.version == VERSION
            and 0 <= self.owner < LANES
            and len(self.peers) == LANES,
            "bad protocol, owner or lane count",
        )
        self.layout.validate(LANES)
        for attr in ("rank", "session", "epoch"):
            require(
                len({getattr(p, attr) for p in self.peers}) == LANES,
                f"duplicate {attr}",
            )
        for h, p in enumerate(self.peers):
            host, _, port = p.session.rpartition(":")
            require(
                host and port.isdecimal() and 0 < int(port) <= 65535,
                "invalid engine session",
            )
            require(
                p.lane == h
                and p.rank >= 0
                and p.session
                and p.epoch
                and p.capacity == self.layout.capacity,
                "lane or capacity mismatch",
            )
            for entry in p.entries:
                entry.validate(LANES, p.capacity)
            spans = sorted((e.base, e.base + e.size) for e in p.entries)
            require(
                all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
                "overlapping shard spans",
            )
            expected = self.layout.shards
            require(
                len(p.entries) == len(expected)
                and all(
                    msgspec.structs.replace(e, base=ref.base) == ref
                    for e, ref in zip(p.entries, expected)
                ),
                "inconsistent shard layout",
            )
        require(
            self.peers[self.owner].entries == self.layout.shards,
            "owner shard bases differ",
        )


class Registration(msgspec.Struct, frozen=True):
    nonce: str
    manifest: Manifest


class Ack(msgspec.Struct, frozen=True):
    nonce: str
    manifest_id: str
    endpoint: str
    prefill_instance: str
    dp_rank: int
    error: str = ""


class Route(msgspec.Struct, frozen=True):
    room: int
    request_key: str
    prefix: int
    dp_rank: int
    endpoint: str
    prefill_instance: str
    manifest_id: str
    owner_session: str
    owner: int
    u: int
    k: int
    generation: int
    lease: str
    page_count: int
    aux: int

    def validate(self, group, identity):
        require(
            self.room > 0
            and self.request_key
            and self.prefix > 0
            and self.lease
            and self.generation > 0,
            "invalid request or lease",
        )
        require(
            self.manifest_id == identity
            and self.owner == group.owner
            and self.owner_session == group.peers[group.owner].session,
            "wrong owner or registration epoch",
        )
        require(
            1 <= self.u <= group.layout.capacity
            and self.k == self.owner * group.layout.capacity + self.u,
            "invalid owner or shard slot",
        )
        require(
            self.page_count == (self.prefix + 255) // 256,
            "expected exactly one entry per prompt page",
        )
        for r in group.layout.aux:
            r.offset(self.aux)


class Receipt(msgspec.Struct, frozen=True):
    route: Route
    mask: int
    error: str

    @property
    def success(self):
        return self.mask == COMPLETE and not self.error


class Plan:
    """One immutable registration and its precomputed per-lane row templates."""

    def __init__(self, transport, source, group):
        source.validate(1)
        group.validate()
        self.transport = transport
        self.source = source
        self.group = group
        self.identity = group.identity
        self.directory = digest(group.peers)
        dst = group.layout
        require(
            source.layers == dst.layers
            and source.draft_count == dst.draft_count
            and [r.stride for r in source.pages] == [r.stride for r in dst.pages]
            and [r.stride for r in source.aux] == [r.stride for r in dst.aux],
            "CSA pages or AUX layout mismatch",
        )
        by_name = {e.name: e for e in source.state}
        require(
            by_name.keys() == {e.name for e in dst.state}, "state identities differ"
        )
        self.rings = []
        for e in dst.state:
            src = by_name[e.name]
            require(src.dtype == e.dtype and src.axis == e.axis, "dtype/axis mismatch")
            if e.axis == -1:
                require(src.shape == e.shape, "ring shape mismatch")
                self.rings.append((src, e))
        self.remotes = []
        self.templates = []
        for h, peer in enumerate(group.peers):
            bases = {e.key: e.base for e in peer.entries}
            if h == group.owner:
                bases.update({e.key: e.base for e in dst.state})
                for kind, regions in (
                    (BufferKind.KV, dst.pages),
                    (BufferKind.AUX, dst.aux),
                ):
                    bases.update(
                        {
                            MooncakeBufferKey(kind, i): r.base
                            for i, r in enumerate(regions)
                        }
                    )
            templates = []
            for e in peer.entries:
                src = by_name[e.name]
                require(src.stride == e.stride * LANES, "KDA stride/window mismatch")
                blocks = compute_mamba_state_slice_byte_blocks(
                    src_item_len=src.stride,
                    dst_item_len=e.stride,
                    src_dim=src.shape[e.axis],
                    dst_dim=e.shape[e.axis],
                    outer_count=math.prod(e.shape[: e.axis]),
                    src_attn_tp_size=1,
                    dst_attn_tp_size=LANES,
                    dst_tp_rank_in_group=h,
                    local_tp_rank_in_group=0,
                    conv_shard_groups=list(src.groups) or None,
                )
                end = 0
                for a, b, n in blocks:
                    require(
                        b == end and n > 0 and 0 <= a <= src.stride - n,
                        "invalid shard range",
                    )
                    end += n
                require(end == e.stride, "incomplete shard coverage")
                templates.append((src, e, copy_ranges(blocks)))
            self.templates.append(templates)
            self.remotes.append(
                transport.import_registration(session_id=peer.session, bases=bases)
            )

    def state_copies(self, slot, route):
        route.validate(self.group, self.identity)
        require(1 <= slot <= self.source.capacity, "invalid KDA source slot")
        plans = []
        for templates in self.templates:
            plans.append(
                [
                    Copy(
                        src.key,
                        e.key,
                        blocks
                        + np.array(
                            [slot * src.stride, route.k * e.stride, 0], dtype=np.uint64
                        ),
                    )
                    for src, e, blocks in templates
                ]
            )
        for src, e in self.rings:
            plans[route.owner].append(
                Copy(
                    src.key,
                    e.key,
                    copy_ranges([(slot * src.stride, route.u * e.stride, e.stride)]),
                )
            )
        return plans

    def copies(self, kind, src_rows, dst_rows):
        require(
            len(src_rows) == len(dst_rows), "unequal source and destination row counts"
        )
        out = []
        src = self.source.pages if kind == BufferKind.KV else self.source.aux
        dst = (
            self.group.layout.pages if kind == BufferKind.KV else self.group.layout.aux
        )
        for i, (a, b) in enumerate(zip(src, dst, strict=True)):
            key = MooncakeBufferKey(kind, i)
            out.append(
                Copy(
                    key,
                    key,
                    copy_ranges(
                        (a.offset(s), b.offset(d), a.stride)
                        for s, d in zip(src_rows, dst_rows)
                    ),
                )
            )
        return out


def batches(copies, max_ranges):
    """Split even a single Conv or page entry at engine descriptor limits."""
    batch = []
    n = total = 0
    for c in copies:
        start = 0
        for i, row in enumerate(c.ranges):
            size = int(row[2])
            require(0 < size <= MAX_BATCH_BYTES, "range above byte limit")
            if n >= max_ranges or total + size > MAX_BATCH_BYTES:
                if i > start:
                    batch.append(Copy(c.src, c.dst, c.ranges[start:i]))
                yield batch
                batch = []
                start = i
                n = total = 0
            total += size
            n += 1
        if len(c.ranges) > start:
            batch.append(Copy(c.src, c.dst, c.ranges[start:]))
    if batch:
        yield batch


class Transfer:
    """Serial room queue, bounded parallel sessions, one frozen terminal result."""

    def __init__(self, plan, route, pages, max_ranges):
        route.validate(plan.group, plan.identity)
        require(
            len(pages) == len(set(pages)) == route.page_count,
            "invalid destination page coverage",
        )
        for page in pages:
            for r in plan.group.layout.pages:
                r.offset(page)
        self.plan = plan
        self.route = route
        self.pages = pages
        self.max_ranges = max_ranges if max_ranges > 0 else 4096
        self.lock = threading.RLock()
        self.poisoned = set()
        self.receipt = None
        self.active = False
        self.next_page = 0
        self.chunks = {}
        self.mask = 0

    @property
    def drained(self):
        with self.lock:
            return self.receipt is not None and not self.active and not self.poisoned

    def cancel(self, reason="cancelled"):
        with self.lock:
            if not self.receipt:
                self.receipt = Receipt(self.route, self.mask, reason or "failed")

    def _write(self, h, copies):
        remote = self.plan.remotes[h]
        for batch in batches(copies, self.max_ranges):
            with self.lock:
                if self.receipt:
                    return False
            try:
                handles = self.plan.transport.write_all(remote, batch)
                require(handles, "transport returned no handles")
                result = self.plan.transport.status_all(handles)
                if result.status is Status.PENDING:
                    # A cancellation stops new batches. It cannot detach
                    # the current handles or certify a drain on timeout.
                    deadline = (
                        time.monotonic()
                        + envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
                    )
                    while (
                        result.status is Status.PENDING and time.monotonic() < deadline
                    ):
                        time.sleep(0.001)
                        result = self.plan.transport.status_all(handles)
                if result.status is not Status.DONE:
                    raise RuntimeError(f"{result.status.name}: {result.reason}")
            except Exception as exc:
                with self.lock:
                    self.poisoned.add(remote.session_id)
                    self.cancel(f"{remote.session_id} h={h}: {exc}")
                return False
        return True

    def send(self, seq, start, pages, final, slot, aux, executor, *, num_tokens=None):
        with self.lock:
            signature = digest((start, pages, final, slot, aux, num_tokens))
            if seq in self.chunks:
                require(self.chunks[seq] == signature, "conflicting duplicate chunk")
                return
            if self.receipt:
                return
            self.active = True
        try:
            stop = start + len(pages)
            require(
                seq == len(self.chunks)
                and start == self.next_page
                and stop <= self.route.page_count,
                "out-of-order or overlong chunk",
            )
            require(
                (not final and pages) or (final and stop == self.route.page_count),
                "incomplete final or empty intermediate chunk",
            )
            # Partial pages must never be advertised before their final token
            # has been written. The last chunk may carry state only.
            end = self.route.prefix if final else stop * 256
            require(
                start * 256 <= end <= self.route.prefix
                and (num_tokens is None or num_tokens == end - start * 256),
                "token count does not match the prompt or page coverage",
            )
            page_copies = (
                self.plan.copies(BufferKind.KV, pages, self.pages[start:stop])
                if pages
                else []
            )
            if final:
                states = self.plan.state_copies(slot, self.route)
                aux_copies = self.plan.copies(BufferKind.AUX, (aux,), (self.route.aux,))
            if page_copies and not self._write(self.route.owner, page_copies):
                return
            self.chunks[seq] = signature
            self.next_page = stop
            if not final:
                return
            futures = []
            try:
                for h, copies in enumerate(states):
                    if self.receipt:
                        break
                    futures.append((h, executor.submit(self._write, h, copies)))
            except Exception as exc:
                self.cancel(f"submit: {exc}")
            finally:
                for h, future in futures:
                    try:
                        if future.result():
                            with self.lock:
                                self.mask |= 1 << h
                    except Exception as exc:
                        self.cancel(f"lane {h}: {exc}")
            if self.mask == COMPLETE and self._write(self.route.owner, aux_copies):
                with self.lock:
                    if not self.receipt:
                        self.receipt = Receipt(self.route, self.mask, "")
            else:
                self.cancel("incomplete write mask")
        except Exception as exc:
            self.cancel(str(exc))
        finally:
            with self.lock:
                self.active = False
