"""Mooncake hooks for KDA direct. No collectives run on control socket threads."""

from __future__ import annotations

import logging
import time
from importlib.metadata import PackageNotFoundError, version

import msgspec
import numpy as np
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mooncake import kda_direct as kd
from sglang.srt.disaggregation.mooncake.kda_control import DecodeControl, PrefillControl
from sglang.srt.environ import envs
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)


def _endpoint(host, port):
    return NetworkAddress(host, int(port)).to_host_port_str()


class DirectManagerMixin:
    direct = None

    def _handle_node_failure(self, failed_bootstrap_addr):
        if getattr(self, "kda_direct", False) is True:
            # CommonKVManager drops these bootstrap entries. Do not reuse an
            # old P process's ACK when its replacement binds the same endpoint.
            with self.connection_lock:
                nonces = {
                    info["kda_nonce"]
                    for key, infos in self.connection_pool.items()
                    if key.startswith(f"{failed_bootstrap_addr}_")
                    for info in infos
                    if "kda_nonce" in info
                }
            self.direct.invalidate_nonces(nonces)
        return super()._handle_node_failure(failed_bootstrap_addr)

    def _init_kda_direct(self):
        kd.require(
            self.enable_deferred_decode_kv_release
            and not self.defer_decode_allocation
            and not self.enable_staging
            and not self.decode_enable_radix_cache
            and not envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get()
            and envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.get() == "te"
            and self.attn_tp_size
            == self.attn_cp_size
            == self.pp_size
            == self.dcp_size
            == self.kv_shard_size
            == 1
            and self.kv_args.page_size == 256
            and not self.server_args.enable_pd_role_switch,
            "requires TE, early allocation, deferred release, TP/CP/PP/DCP 1, 256-token pages, "
            "no staging, role switching, decode radix, or AUX TCP",
        )
        layout = self.kv_args.kda_layout
        if self.disaggregation_mode.value == "prefill":
            self.direct = PrefillControl(
                self.transport,
                layout,
                _endpoint(self.local_ip, self.rank_port),
                self.attn_dp_rank,
            )
            self._kda_targets = {}
        else:
            from sglang.srt.distributed.parallel_state import get_kda_tp_group

            self.direct = DecodeControl.gather(
                get_kda_tp_group(), self.get_session_id(), layout
            )
        versions = {}
        for package in ("mooncake-transfer-engine", "torch", "torch-npu"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = "unknown"
        logger.info(
            "%s session=%s engine=%s protocol=%s lanes=%d conv_window=%d versions=%s",
            kd.VERSION,
            self.get_session_id(),
            type(self.engine).__name__,
            self.engine.protocol,
            kd.LANES,
            layout.window,
            versions,
        )

    def _kda_notify(self, addr, tag, body):
        try:
            self._send_multipart_locked(
                addr.to_tcp(), [tag, msgspec.msgpack.encode(body)], is_ipv6=addr.is_ipv6
            )
        except Exception:
            # A retry of a route/abort only replays immutable control messages.
            logger.exception("Failed to send %s to %s", tag, addr)

    def _kda_register(self, msg, info):
        kd.require(len(msg) == 25, "missing direct registration extension")
        reg = msgspec.msgpack.decode(msg[24], type=kd.Registration)
        session = info.mooncake_session_id
        addr = NetworkAddress(info.endpoint, info.dst_port)
        layout = reg.manifest.layout
        try:
            kd.require(
                info.dst_attn_tp_size == info.dst_dcp_size == 1
                and not info.staging_base_ptr
                and tuple(info.dst_kv_layer_ids) == layout.layers
                and info.num_draft_entries == layout.draft_count
                and info.dst_kv_ptrs == [r.base for r in layout.pages]
                and info.dst_kv_item_lens == [r.stride for r in layout.pages]
                and info.dst_aux_ptrs == [r.base for r in layout.aux]
                and info.dst_aux_item_lens == [r.stride for r in layout.aux]
                and info.dst_state_data_ptrs == [[e.base for e in layout.state]]
                and info.dst_state_item_lens == [[e.stride for e in layout.state]]
                and info.dst_state_layer_ids == [[e.layer for e in layout.state]]
                and info.dst_state_dim_per_tensor
                == [[e.shape[e.axis] if e.axis >= 0 else 0 for e in layout.state]],
                "registration and owner manifest disagree",
            )
            previous = self._kda_targets.get(reg.manifest.identity)
            kd.require(
                previous is None
                or previous.to_host_port_str() == addr.to_host_port_str(),
                "owner control endpoint changed without a new registration",
            )
            peer = self._import_peer(session, info)
            ack = self.direct.register(reg, session, on_revoke=self._kda_revoke)
            with self.session_lock:
                self._kda_targets[ack.manifest_id] = addr
                self._peers[session] = peer
                self.decode_kv_args_table[session] = info
                self.state_layout_rejections.pop(session, None)
        except Exception as exc:
            logger.exception("Rejected direct registration for %s", session)
            # A malformed or retired directory can name a healthy session
            # from another registration. Only fence the matching live owner.
            plan = self.direct.plans.get(reg.manifest.identity)
            if session not in self.direct.sessions or (
                plan is not None
                and plan.directory not in self.direct.revoked
                and plan.group.peers[plan.group.owner].session == session
            ):
                with self.session_lock:
                    self.state_layout_rejections[session] = str(exc)
            ack = kd.Ack(
                reg.nonce,
                reg.manifest.identity,
                self.direct.endpoint,
                self.direct.instance,
                self.direct.rank,
                str(exc),
            )
        self._kda_notify(addr, kd.REGISTERED, ack)

    def _kda_revoke(self, x):
        # The registration thread holds the control lock. A cancelled queued
        # chunk never becomes a writer, so it cannot report the failure.
        room = x.route.room
        if room in self.direct.senders:
            self.record_failure(room, x.receipt.error)
            self.update_status(room, KVPoll.Failed)
        elif x.drained and room not in self.direct.quarantined:
            self.direct.retire(room)
            self.transfer_infos.pop(room, None)

    def _kda_route(self, msg, info):
        kd.require(len(msg) == 11, "missing direct route")
        route = msgspec.msgpack.decode(msg[10], type=kd.Route)
        room = route.room
        ctl = self.direct
        addr = self._kda_targets.get(route.manifest_id)
        kd.require(
            addr
            and addr.to_host_port_str() == _endpoint(info.endpoint, info.dst_port)
            and room == info.room
            and info.mooncake_session_id == route.owner_session
            and info.required_dst_info_num == 1
            and not info.decode_prefix_len
            and not info.is_dummy
            and info.dst_device_kv_indices is None
            and info.dst_state_indices == [[route.u]]
            and info.dst_aux_index == route.aux,
            "invalid destination metadata",
        )
        pages = tuple(map(int, info.dst_kv_indices))
        with ctl.lock:
            if route in ctl.retired:
                receipt, signature = ctl.retired[route]
                kd.require(signature == kd.digest(pages), "conflicting route retry")
            else:
                fresh = room not in ctl.live
                transfer = ctl.open(route, pages, self.max_transfer_batch_indices)
                receipt = transfer.receipt
                if fresh:
                    self.transfer_infos[room] = {route.owner_session: info}
                    if room in ctl.senders:
                        self._on_transfer_info_ready(room)
        if receipt:
            self._kda_notify(addr, kd.RESULT, receipt)

    def _kda_abort(self, msg):
        kd.require(len(msg) == 2, "bad abort frame")
        route = msgspec.msgpack.decode(msg[1], type=kd.Route)
        ctl = self.direct
        with ctl.lock:
            x = ctl.live.get(route.room)
            drained = ctl.abort(route)
            if x and x.route == route:
                if route.room not in ctl.live:
                    self.transfer_infos.pop(route.room, None)
                elif not x.receipt.success and route.room in ctl.senders:
                    self._mark_aborted_by_decode(route.room)
        if drained:
            self._kda_notify(self._kda_targets[route.manifest_id], kd.DRAINED, route)

    def _kda_receive(self, msg):
        kd.require(len(msg) == 2, "invalid direct control message")
        tag, data = msg
        if tag == kd.REGISTERED:
            self.direct.accept(msgspec.msgpack.decode(data, type=kd.Ack))
        elif tag == kd.DRAINED:
            self.direct.note_drained(msgspec.msgpack.decode(data, type=kd.Route))
        elif tag == kd.RESULT:
            receipt = msgspec.msgpack.decode(data, type=kd.Receipt)
            # Keep the room pinned until the matching result is published.
            with self.direct.lock:
                if self.direct.finish(receipt):
                    room = receipt.route.room
                    # An undrained lease outlives the receiver status. Preserve
                    # drain evidence without recreating a stale failure record.
                    if room not in self.request_status:
                        return
                    if not receipt.success:
                        self.record_failure(room, receipt.error)
                    self.update_status(
                        room, KVPoll.Success if receipt.success else KVPoll.Failed
                    )
        else:
            raise ValueError(f"Unsupported direct control message: {tag!r}")

    def _kda_finish(self, x):
        ctl = self.direct
        with ctl.lock:
            if (
                ctl.live.get(x.route.room) is not x
                or x.active
                or not x.receipt
                or x.route in ctl.notified
            ):
                return
            ctl.notified.add(x.route)
            if x.poisoned:
                with self.session_lock:
                    self.failed_sessions.update(x.poisoned)
                logger.error(
                    "KDA DMA not drained: isolating room=%s sessions=%s",
                    x.route.room,
                    x.poisoned,
                )
            if x.route.room in ctl.senders:
                if not x.receipt.success:
                    self.record_failure(x.route.room, x.receipt.error)
                self.update_status(
                    x.route.room, KVPoll.Success if x.receipt.success else KVPoll.Failed
                )
            drained = x.route in ctl.aborted and x.drained
        addr = self._kda_targets[x.route.manifest_id]
        self._kda_notify(addr, kd.RESULT, x.receipt)
        if drained:
            self._kda_notify(addr, kd.DRAINED, x.route)

    def _kda_work(self, chunk, executor):
        room = chunk.room
        x = None
        try:
            # The room can be reused while its previous work is still queued.
            # Pin the transfer to the source's original send record. Retirement
            # cancels this exact transfer before releasing either allocation.
            with self.direct.lock:
                if (
                    chunk.send_record is None
                    or (self._send_records or {}).get(room) is not chunk.send_record
                ):
                    return
                x = self.direct.writer(room)
            if x is None:
                return
            for event in (chunk.wait_event, chunk.indices_event):
                if event is not None:
                    event.synchronize()
            if self.check_status(room) == KVPoll.Failed:
                x.cancel()
                return
            with self.session_lock:
                for remote in x.plan.remotes:
                    sid = remote.session_id
                    kd.require(
                        sid not in self.failed_sessions
                        and sid not in self.state_layout_rejections,
                        f"unavailable session {sid}",
                    )
            pages = tuple(map(int, chunk.prefill_kv_indices))
            slot = None
            if chunk.is_last_chunk:
                rows = np.asarray(chunk.state_indices)
                kd.require(
                    rows.size == 1 and rows.dtype.kind in "iu",
                    "invalid source state rows",
                )
                slot = int(rows.item())
            kd.require(chunk.num_kv_tokens is not None, "missing chunk token count")
            x.send(
                chunk.chunk_seq,
                chunk.index_slice.start,
                pages,
                chunk.is_last_chunk,
                slot,
                chunk.prefill_aux_index,
                executor,
                num_tokens=chunk.num_kv_tokens,
            )
        except Exception as exc:
            logger.exception("KDA send failed for room %s", room)
            if x:
                x.cancel(str(exc))
        finally:
            self.note_send_finished(room, chunk.send_record)
            if x:
                self._kda_finish(x)


class DirectSenderMixin:
    _kda_owner = False
    _kda_closed = False
    _kda_retiring = None

    def bind_kda_source(self, request_key, prefix):
        if getattr(self, "_duplicate_kda_room", False):
            return
        mgr = self.kv_mgr
        room = self.bootstrap_room
        with mgr.direct.lock:
            try:
                x = mgr.direct.bind(room, request_key, prefix)
                self._kda_owner = True
                if x:
                    mgr._on_transfer_info_ready(room)
            except ValueError as exc:
                self.conclude_state = KVPoll.Failed
                # The room has no other sender. Retire any mismatched route
                # with this failed request rather than leaving its slot live.
                self._kda_owner = True
                mgr.record_failure(room, str(exc))
                mgr.update_status(room, KVPoll.Failed)

    def kda_source_idle(self):
        x = self.kv_mgr.direct.live.get(self.bootstrap_room)
        return x is None or (
            not x.active
            and not x.poisoned
            and self.kv_mgr.send_counts(self.bootstrap_room)[0]
            == self.kv_mgr.send_counts(self.bootstrap_room)[1]
        )

    def hold_kda_source(self, req, *, release=None, resource="kv"):
        """Final allocator guard, including scheduler abort and metadata free."""
        if not self._kda_owner:
            return False
        ctl = self.kv_mgr.direct
        with ctl.lock:
            x = ctl.live.get(self.bootstrap_room)
            if x is None or (self._kda_closed and self._kda_retiring != x.route):
                return False
            x.cancel("source retired")
            if x.drained:
                return False
            if ctl.quarantined.get(self.bootstrap_room) is None:
                logger.error(
                    "Quarantining KDA source pages, state and AUX for room %s",
                    self.bootstrap_room,
                )
                ctl.quarantined[self.bootstrap_room] = req
            if release is not None:
                ctl.callbacks.setdefault(self.bootstrap_room, {}).setdefault(
                    resource, release
                )
            return True

    def poll(self):
        if self._kda_owner and not self._kda_closed:
            x = self.kv_mgr.direct.live.get(self.bootstrap_room)
            if x and x.active:
                return KVPoll.Transferring
        return super().poll()

    def abort(self):
        if getattr(self.kv_mgr, "kda_direct", False) is not True:
            return super().abort()
        if self._kda_owner and not self._kda_closed:
            x = self.kv_mgr.direct.live.get(self.bootstrap_room)
            if x:
                x.cancel("Aborted by AbortReq.")
                self.kv_mgr._kda_finish(x)
                if x.receipt.success:
                    return
            self.kv_mgr.record_failure(self.bootstrap_room, "Aborted by AbortReq.")
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        self.conclude_state = KVPoll.Failed

    def clear(self):
        if getattr(self.kv_mgr, "kda_direct", False) is True:
            ctl = self.kv_mgr.direct
            with ctl.lock:
                if not self._kda_owner or self._kda_closed:
                    return
                x = ctl.live.get(self.bootstrap_room)
                if x:
                    self._kda_retiring = x.route
                # The allocator guard can run after clear, while an old DMA
                # is still draining. It must never cancel the next occupant.
                self._kda_closed = True
                ctl.retire(self.bootstrap_room)
                return super().clear()
        return super().clear()


class DirectReceiverMixin:
    _kda_prepared = None
    _kda_published = None
    _kda_last_abort = 0.0

    def _register_kv_args(self):
        if getattr(self.kv_mgr, "kda_direct", False) is not True:
            return super()._register_kv_args()
        kd.require(
            len(self.bootstrap_infos) == 1
            and self.required_dst_info_num == self.required_prefill_response_num == 1,
            "expected one prefill endpoint",
        )
        info = self.bootstrap_infos[0]
        reg = self.kv_mgr.direct.registration(
            _endpoint(info["rank_ip"], info["rank_port"]), self.prefill_dp_rank
        )
        info["kda_nonce"] = reg.nonce
        if not self.kv_mgr.direct.claim_registration(reg.nonce):
            return True
        msg = self.kv_mgr.build_receiver_registration_message()
        msg.append(msgspec.msgpack.encode(reg))
        return self._send_bootstrap_message(
            bootstrap_info=info, message=msg, operation="_register_kv_args"
        )

    def invalidate_cached_bootstrap_infos(self):
        if getattr(self.kv_mgr, "kda_direct", False) is True:
            for info in getattr(self, "bootstrap_infos", None) or ():
                self.kv_mgr.direct.invalidate(
                    _endpoint(info["rank_ip"], info["rank_port"]),
                    self.prefill_dp_rank,
                    info.get("kda_nonce"),
                )
        super().invalidate_cached_bootstrap_infos()

    def _poll(self):
        if (
            getattr(self.kv_mgr, "kda_direct", False) is True
            and self.conclude_state is None
            and self.kv_mgr.check_status(self.bootstrap_room) == KVPoll.Bootstrapping
            and getattr(self, "bootstrap_infos", None)
        ):
            try:
                if self.kv_mgr.direct.ready(self.bootstrap_infos[0]["kda_nonce"]):
                    self._prefill_wait_start = None
                    self.kv_mgr.update_status(
                        self.bootstrap_room, KVPoll.WaitingForInput
                    )
                elif (
                    self._prefill_wait_start
                    and time.time() - self._prefill_wait_start
                    >= self.kv_mgr.waiting_timeout
                ):
                    raise ValueError("Timed out waiting for direct registration ACK")
            except ValueError as exc:
                self.invalidate_cached_bootstrap_infos()
                self.kv_mgr.record_failure(self.bootstrap_room, str(exc))
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
        return super()._poll()

    def prepare_kda_direct(self, *, request_key, prefix_len, owner_slot, generation):
        try:
            kd.require(self._kda_prepared is None, "PREPARE repeated")
            self._kda_prepared = self.kv_mgr.direct.prepare(
                self.bootstrap_infos[0]["kda_nonce"],
                self.bootstrap_room,
                request_key,
                int(prefix_len),
                int(owner_slot),
                int(generation),
            )
        except ValueError as exc:
            self._kda_prepared = None
            self.kv_mgr.record_failure(self.bootstrap_room, str(exc))
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)

    def _send_bootstrap_message(self, *, bootstrap_info, message, operation):
        if (
            getattr(self.kv_mgr, "kda_direct", False) is True
            and operation == "send_metadata"
        ):
            from sglang.srt.disaggregation.common.utils import unpack_int_lists

            try:
                kd.require(
                    self._kda_prepared
                    and self._owns_bootstrap_room
                    and not self.abort_notified
                    and self.kv_mgr.direct.ready(bootstrap_info["kda_nonce"])
                    and message[7:10] == [b"1", b"0", b""],
                    "destination not authorized",
                )
                [[u]] = unpack_int_lists(message[6], "i")
                pages = tuple(map(int, np.frombuffer(message[4], dtype=np.int32)))
                self._kda_published = self.kv_mgr.direct.publish(
                    self._kda_prepared, pages, u, int(message[5])
                )
                message.append(msgspec.msgpack.encode(self._kda_published))
            except ValueError as exc:
                self.kv_mgr.record_failure(self.bootstrap_room, str(exc))
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
                return False
        return super()._send_bootstrap_message(
            bootstrap_info=bootstrap_info, message=message, operation=operation
        )

    def _send_abort_notification(self, *, force_arm=False):
        if getattr(self.kv_mgr, "kda_direct", False) is not True:
            return super()._send_abort_notification(force_arm=force_arm)
        if self._kda_published is not None:
            self._kda_last_abort = time.monotonic()
            info = self.bootstrap_infos[0]
            try:
                sock, lock = self._connect_to_bootstrap_server(info)
                with lock:
                    sock.send_multipart(
                        [kd.ABORT, msgspec.msgpack.encode(self._kda_published)]
                    )
            except Exception:
                logger.exception(
                    "Direct abort failed for room %s; keeping slots isolated",
                    self.bootstrap_room,
                )

    def is_abort_release_safe(self):
        if getattr(self.kv_mgr, "kda_direct", False) is not True:
            return super().is_abort_release_safe()
        if self.kv_mgr.direct.safe(self._kda_published):
            return True
        if time.monotonic() - self._kda_last_abort > 1.0:
            self._send_abort_notification(force_arm=True)
        return False

    def _clear(self):
        if getattr(self.kv_mgr, "kda_direct", False) is not True:
            return super()._clear()
        with self.kv_mgr.direct.lock:
            # failure_exception() calls clear() before the deferred release
            # queue checks the proof. Keep an undrained lease addressable.
            if self.kv_mgr.direct.safe(self._kda_published):
                self.kv_mgr.direct.release(self._kda_published)
                self._kda_published = None
            self._kda_prepared = None
            super()._clear()
            self._owns_bootstrap_room = False
