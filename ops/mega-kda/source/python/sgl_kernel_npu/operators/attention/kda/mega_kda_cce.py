"""Standalone zero-dependency CCE MegaKDA v5-ReplaySSM wrapper for SGLang on Ascend 950 (ARCH35).

Works with ZERO dependency on ``sgl_kernel_npu`` — simply place ``mega_kda_cce.py``
and ``libmega_kda_cce.so`` in the same directory (or set ``SGL_MEGA_KDA_CCE_SO``)
and import directly:

    from mega_kda_cce import mega_recurrent_kda, commit_kda_replayssm
"""

from __future__ import annotations

import os
import pathlib
import struct
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

_LOAD_LOCK = threading.Lock()
_LOADED_SO: Optional[str] = None


def load_library(so_path: Optional[str] = None) -> str:
    """Load ``libmega_kda_cce.so`` and register ``torch.ops.cce.{mega_recurrent_kda,commit_kda_replayssm}``."""
    global _LOADED_SO
    if _LOADED_SO is not None and hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
        return _LOADED_SO
    with _LOAD_LOCK:
        if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
            return _LOADED_SO or "<preloaded>"
        candidates = []
        if so_path:
            candidates.append(pathlib.Path(so_path))
        env_so = os.environ.get("SGL_MEGA_KDA_CCE_SO", "").strip()
        if env_so:
            candidates.append(pathlib.Path(env_so))
        candidates.append(pathlib.Path(__file__).resolve().parent / "libmega_kda_cce.so")
        last_err: Optional[Exception] = None
        for cand in candidates:
            if cand.is_file():
                try:
                    torch.ops.load_library(str(cand))
                    if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
                        _LOADED_SO = str(cand)
                        return _LOADED_SO
                except Exception as exc:
                    last_err = exc
        searched = ", ".join(str(c) for c in candidates)
        msg = f"Failed to load libmega_kda_cce.so (searched: {searched})"
        if last_err is not None:
            raise RuntimeError(f"{msg}; last error: {last_err}") from last_err
        raise RuntimeError(msg)


def _pass_idx(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    # Native int32/int64 on-device support: zero Cast kernel overhead!
    if t is not None and not t.is_contiguous():
        return t.contiguous()
    return t


def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: Optional[torch.Tensor],
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    replayssm_ring_indices: Optional[torch.Tensor] = None,
    replayssm_track_indices: Optional[torch.Tensor] = None,
    replayssm_steps_to_track: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    head_start: Optional[int] = None,
    head_end: Optional[int] = None,
    output_gate_a_weight: Optional[torch.Tensor] = None,
    output_gate_b_weight: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    qkv_projection_weight_scale: Optional[torch.Tensor] = None,
    decay_projection_a_weight_scale: Optional[torch.Tensor] = None,
    beta_projection_weight_scale: Optional[torch.Tensor] = None,
    output_projection_weight_scale: Optional[torch.Tensor] = None,
    output_gate_a_weight_scale: Optional[torch.Tensor] = None,
    hidden_states_scale: Optional[torch.Tensor] = None,
    mx_quant_scale_alg: int = 0,
    seq_gather_src: Optional[torch.Tensor] = None,
    seq_gather_dst: Optional[torch.Tensor] = None,
    seq_pad_mask: Optional[torch.Tensor] = None,
    seq_out_zero_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    tp_peer_sym_ptrs: Optional[torch.Tensor] = None,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    tp_epoch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in standalone replacement with MXFP8 W8A8, fused low-rank gate, zero-copy weights/indices/2D ragged, ReplaySSM, Dual-Pool Legacy, and optional in-kernel KDA-TP AllGather+ReduceScatter."""
    load_library()
    return torch.ops.cce.mega_recurrent_kda(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        recurrent_state,
        _pass_idx(conv_state_indices),
        _pass_idx(ssm_state_indices),
        _pass_idx(conv_num_accepted_tokens),
        _pass_idx(num_accepted_tokens),
        A_log,
        dt_bias,
        float(scale),
        float(lower_bound),
        float(rms_norm_eps),
        output_gate,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        _pass_idx(replayssm_ring_indices),
        _pass_idx(replayssm_track_indices),
        _pass_idx(replayssm_steps_to_track),
        pad_slot_id,
        initial_state_source,
        _pass_idx(initial_state_indices),
        head_start,
        head_end,
        output_gate_a_weight,
        output_gate_b_weight,
        _pass_idx(query_start_loc),
        seq_len,
        qkv_projection_weight_scale,
        decay_projection_a_weight_scale,
        beta_projection_weight_scale,
        output_projection_weight_scale,
        output_gate_a_weight_scale,
        hidden_states_scale,
        int(mx_quant_scale_alg),
        _pass_idx(seq_gather_src),
        _pass_idx(seq_gather_dst),
        _pass_idx(seq_pad_mask),
        _pass_idx(seq_out_zero_mask),
        out,
        tp_peer_sym_ptrs,
        int(tp_rank),
        int(tp_world_size),
        tp_epoch,
    )


_KDA_TP_SYM_MAGIC = 0x4B4441545053594D


def _align512(n: int) -> int:
    return ((int(n) + 511) // 512) * 512


class KdaTpCommContext:
    """One-time HCCS P2P IPC symmetric buffer context for single-kernel MegaKDA-TP.

    Allocates a double-buffered symmetric HBM arena on each rank, exchanges IPC keys
    once via ``process_group``, and exposes static NPU tensors (``peer_sym_ptrs`` and
    ``epoch``) that are 100% compatible with static ``NPUGraph`` capture and replay.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        max_local_tokens: int,
        hidden_size: int = 7168,
        process_group: Any = None,
        device: Optional[torch.device] = None,
    ) -> None:
        load_library()
        if world_size < 2 or world_size > 8:
            raise ValueError(f"KdaTpCommContext requires world_size in [2, 8], got {world_size}")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"KdaTpCommContext requires rank in [0, {world_size}), got {rank}")
        if max_local_tokens <= 0 or hidden_size <= 0 or (hidden_size % 128) != 0:
            raise ValueError(
                f"Invalid max_local_tokens={max_local_tokens} or hidden_size={hidden_size} (must be multiple of 128)"
            )

        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_local_tokens = int(max_local_tokens)
        self.hidden_size = int(hidden_size)
        self._process_group = process_group
        self._closed = False
        self._local_ptr: int = 0
        self._local_key: Optional[torch.Tensor] = None
        self._peer_keys: List[torch.Tensor] = []

        if device is None:
            dev_idx = torch.npu.current_device()
            self.device = torch.device(f"npu:{dev_idx}")
        else:
            self.device = torch.device(device)
            dev_idx = self.device.index if self.device.index is not None else torch.npu.current_device()
        self.dev_idx = int(dev_idx)

        h_sc = self.hidden_size // 32
        x_bytes = _align512(self.max_local_tokens * self.hidden_size)
        sc_bytes = _align512(self.max_local_tokens * h_sc)
        partial_bytes = _align512(self.world_size * self.max_local_tokens * self.hidden_size * 2)
        sig_bytes = _align512(512)

        off_x0 = 512
        off_x1 = off_x0 + x_bytes
        off_sc0 = off_x1 + x_bytes
        off_sc1 = off_sc0 + sc_bytes
        off_p0 = off_sc1 + sc_bytes
        off_p1 = off_p0 + partial_bytes
        off_sig0 = off_p1 + partial_bytes
        off_sig1 = off_sig0 + sig_bytes
        self.total_sym_bytes = _align512(off_sig1 + sig_bytes)
        self.off_x_fp8 = (off_x0, off_x1)
        self.off_x_scale = (off_sc0, off_sc1)
        self.off_partial = (off_p0, off_p1)
        self.off_sig = (off_sig0, off_sig1)

        cce = torch.ops.cce
        self._local_ptr = int(cce.kda_tp_alloc_sym(self.total_sym_bytes))
        hdr = torch.tensor(
            [
                _KDA_TP_SYM_MAGIC,
                off_x0, off_x1,
                off_sc0, off_sc1,
                off_p0, off_p1,
                off_sig0, off_sig1,
                self.max_local_tokens,
                self.hidden_size,
                self.world_size,
                0, 0, 0, 0,
            ],
            dtype=torch.int64,
        )
        rc_hdr = int(cce.kda_tp_write_sym_header(self._local_ptr, hdr))
        if rc_hdr != 0:
            self.close()
            raise RuntimeError(f"kda_tp_write_sym_header failed with rc={rc_hdr}")

        self.effective_cores = int(cce.kda_tp_get_effective_cores(self.dev_idx))
        my_meta = (self.dev_idx, os.getpid(), self.effective_cores)
        all_meta: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_meta, my_meta, group=process_group)
        all_devs = [int(m[0]) for m in all_meta]
        all_pids = [int(m[1]) for m in all_meta]
        all_cores = [int(m[2]) for m in all_meta]
        if len(set(all_cores)) > 1:
            self.close()
            raise RuntimeError(
                "KdaTpCommContext requires homogeneous effective AI Core quota across all TP ranks to prevent "
                f"cross-rank dispatch/barrier protocol divergence, got per-rank effective_cores={all_cores} "
                f"(rank {self.rank}: {self.effective_cores}). Align torch.npu.set_stream_limit, device resource "
                "limits, and MEGAKDA_NUM_AI_CORES across all ranks."
            )

        for r, peer_dev in enumerate(all_devs):
            if r != self.rank and peer_dev != self.dev_idx:
                cce.kda_tp_enable_peer_access(peer_dev)

        exp_out = cce.kda_tp_ipc_export_key(self._local_ptr, self.total_sym_bytes, 1)
        rc_exp = struct.unpack("<i", bytes(exp_out[128:132].tolist()))[0]
        if rc_exp != 0:
            exp_out = cce.kda_tp_ipc_export_key(self._local_ptr, self.total_sym_bytes, 0)
            rc_exp = struct.unpack("<i", bytes(exp_out[128:132].tolist()))[0]
            if rc_exp != 0:
                self.close()
                raise RuntimeError(f"kda_tp_ipc_export_key failed with rc={rc_exp}")
            rc_pid = int(cce.kda_tp_ipc_set_import_pids(exp_out[:128], torch.tensor(all_pids, dtype=torch.int32)))
            if rc_pid != 0:
                self.close()
                raise RuntimeError(f"kda_tp_ipc_set_import_pids failed with rc={rc_pid}")

        self._local_key = exp_out[:128].clone()
        key_bytes = bytes(self._local_key.tolist())
        all_keys: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_keys, key_bytes, group=process_group)

        peer_ptrs = [0] * self.world_size
        for r in range(self.world_size):
            if r == self.rank:
                peer_ptrs[r] = self._local_ptr
            else:
                kt = torch.tensor(list(all_keys[r]), dtype=torch.uint8)
                res = cce.kda_tp_ipc_import_key(kt, 1)
                imp_rc, imp_ptr = int(res[0].item()), int(res[1].item())
                if imp_rc != 0:
                    res = cce.kda_tp_ipc_import_key(kt, 0)
                    imp_rc, imp_ptr = int(res[0].item()), int(res[1].item())
                if imp_rc != 0 or imp_ptr == 0:
                    self.close()
                    raise RuntimeError(f"Rank {self.rank} failed to import IPC key from rank {r}: rc={imp_rc}")
                peer_ptrs[r] = imp_ptr
                self._peer_keys.append(kt)

        dist.barrier(group=process_group)
        self.peer_sym_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=self.device)
        self.epoch = torch.zeros((1,), dtype=torch.int64, device=self.device)

    def as_kwargs(self) -> Dict[str, Any]:
        """Return keyword arguments to pass directly to ``mega_recurrent_kda`` / ``mega_kda_tp``."""
        return {
            "tp_peer_sym_ptrs": self.peer_sym_ptrs,
            "tp_rank": self.rank,
            "tp_world_size": self.world_size,
            "tp_epoch": self.epoch,
        }

    def check_dispatch_consensus(
        self,
        b_local: int,
        seq_len: int,
        num_heads: int = 12,
        *,
        weight_nd: bool = True,
        has_replayssm: bool = True,
        rec_state_is_bf16: bool = True,
        has_seq_gather: bool = False,
        is_mxfp8: bool = True,
        gate_rank: int = 128,
        process_group: Any = None,
    ) -> Tuple[int, ...]:
        """Verify all TP ranks resolve identical kernel dispatch & P2P barrier protocol on the active NPU stream.

        Intended to be called once per captured shape (e.g., before ``NPUGraph`` capture) with zero
        per-layer hot-path overhead. Raises ``RuntimeError`` immediately on any cross-rank divergence
        instead of hanging in device-side HCCS signal polling.
        """
        load_library()
        sig_t = torch.ops.cce.kda_tp_query_dispatch_signature(
            int(b_local),
            int(seq_len),
            int(num_heads),
            self.hidden_size,
            self.world_size,
            bool(weight_nd),
            bool(has_replayssm),
            bool(rec_state_is_bf16),
            bool(has_seq_gather),
            bool(is_mxfp8),
            int(gate_rank),
            self.dev_idx,
        )
        my_sig = tuple(int(x) for x in sig_t.tolist())
        pg = self._process_group if process_group is None else process_group
        all_sigs: List[Any] = [None] * self.world_size
        dist.all_gather_object(all_sigs, my_sig, group=pg)
        if len(set(all_sigs)) > 1:
            fields = (
                "num_cores", "B", "num_groups", "group_b", "is_dm",
                "is_n12_mg", "protocol_id", "use_tp_ilv", "use_rc4_tilepipe", "launch_flags",
            )
            detail = ", ".join(
                f"rank{r}={dict(zip(fields, s))}" for r, s in enumerate(all_sigs)
            )
            raise RuntimeError(
                "MegaKDA-TP cross-rank dispatch signature mismatch detected on active stream "
                f"(b_local={b_local}, seq_len={seq_len}, num_heads={num_heads}, world_size={self.world_size}): "
                f"{detail}. Align stream core limits and MEGAKDA_* env flags across all TP ranks before launch."
            )
        return my_sig

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        cce = getattr(torch.ops, "cce", None)
        if cce is None:
            return
        for kt in self._peer_keys:
            try:
                cce.kda_tp_ipc_close(kt)
            except Exception:
                pass
        self._peer_keys.clear()
        if self._local_key is not None:
            try:
                cce.kda_tp_ipc_close(self._local_key)
            except Exception:
                pass
            self._local_key = None
        if self._local_ptr != 0:
            try:
                cce.kda_tp_free_sym(self._local_ptr)
            except Exception:
                pass
            self._local_ptr = 0

    def __del__(self) -> None:
        self.close()


def create_kda_tp_comm(
    rank: int,
    world_size: int,
    max_local_tokens: int,
    hidden_size: int = 7168,
    process_group: Any = None,
    device: Optional[torch.device] = None,
) -> KdaTpCommContext:
    """Create a reusable HCCS P2P symmetric communication context for ``mega_kda_tp`` / ``mega_recurrent_kda``."""
    return KdaTpCommContext(
        rank=rank,
        world_size=world_size,
        max_local_tokens=max_local_tokens,
        hidden_size=hidden_size,
        process_group=process_group,
        device=device,
    )


def mega_kda_tp(
    *args: Any,
    comm: Optional[KdaTpCommContext] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Concise alias for ``mega_recurrent_kda`` with in-kernel KDA-TP AllGather + ReduceScatter."""
    if comm is not None:
        kwargs.setdefault("tp_peer_sym_ptrs", comm.peer_sym_ptrs)
        kwargs.setdefault("tp_rank", comm.rank)
        kwargs.setdefault("tp_world_size", comm.world_size)
        kwargs.setdefault("tp_epoch", comm.epoch)
    return mega_recurrent_kda(*args, **kwargs)


def commit_kda_replayssm(
    checkpoint_state: torch.Tensor,
    replayssm_rawv: torch.Tensor,
    replayssm_rawk: torch.Tensor,
    replayssm_g: torch.Tensor,
    replayssm_beta: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    ring_indices: Optional[torch.Tensor] = None,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
) -> None:
    """Multi-layer / single-layer bit-exact ReplaySSM commit/flush into checkpoint_state."""
    load_library()
    torch.ops.cce.commit_kda_replayssm(
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        _pass_idx(ssm_state_indices),
        _pass_idx(accept_lens),
        _pass_idx(ring_indices),
        _pass_idx(mamba_track_indices),
        _pass_idx(mamba_steps_to_track),
        int(null_block_id),
    )


def get_workspace_bytes(
    B: int,
    S: int,
    N: int,
    has_ext_gate: bool = False,
    gate_rank: int = 0,
    is_mxfp8: bool = False,
    H: int = 0,
) -> int:
    """Return exact transient workspace bytes required for (B, S, N, has_ext_gate, gate_rank, is_mxfp8, H)."""
    load_library()
    return int(
        torch.ops.cce.mega_kda_workspace_bytes(
            int(B), int(S), int(N), bool(has_ext_gate), int(gate_rank), bool(is_mxfp8), int(H)
        )
    )


def get_cached_workspace_bytes() -> int:
    """Return persistent cached workspace bytes (always 0 in v4/v5)."""
    load_library()
    return int(torch.ops.cce.mega_kda_cached_workspace_bytes())


def clear_workspace_cache() -> None:
    """No-op kept for API compatibility."""
    load_library()
    torch.ops.cce.mega_kda_clear_workspace_cache()


def kda_tp_get_effective_cores(device: Optional[torch.device] = None) -> int:
    """Return effective AI Core quota on the active stream of ``device`` (or current NPU device)."""
    load_library()
    dev_id = -1
    if device is not None:
        d = torch.device(device)
        dev_id = d.index if d.index is not None else torch.npu.current_device()
    return int(torch.ops.cce.kda_tp_get_effective_cores(int(dev_id)))


def kda_tp_query_dispatch_signature(
    b_local: int,
    seq_len: int,
    num_heads: int = 12,
    hidden_size: int = 7168,
    world_size: int = 8,
    *,
    weight_nd: bool = True,
    has_replayssm: bool = True,
    rec_state_is_bf16: bool = True,
    has_seq_gather: bool = False,
    is_mxfp8: bool = True,
    gate_rank: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[int, ...]:
    """Return 10-int dispatch signature tuple on the active NPU stream for TP consensus verification."""
    load_library()
    dev_id = -1
    if device is not None:
        d = torch.device(device)
        dev_id = d.index if d.index is not None else torch.npu.current_device()
    sig_t = torch.ops.cce.kda_tp_query_dispatch_signature(
        int(b_local),
        int(seq_len),
        int(num_heads),
        int(hidden_size),
        int(world_size),
        bool(weight_nd),
        bool(has_replayssm),
        bool(rec_state_is_bf16),
        bool(has_seq_gather),
        bool(is_mxfp8),
        int(gate_rank),
        int(dev_id),
    )
    return tuple(int(x) for x in sig_t.tolist())


__all__ = [
    "load_library",
    "mega_recurrent_kda",
    "mega_kda_tp",
    "KdaTpCommContext",
    "create_kda_tp_comm",
    "kda_tp_get_effective_cores",
    "kda_tp_query_dispatch_signature",
    "commit_kda_replayssm",
    "get_workspace_bytes",
    "get_cached_workspace_bytes",
    "clear_workspace_cache",
]
