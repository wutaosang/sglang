import logging
import math
import os
from contextlib import nullcontext
from typing import Optional

import torch
from sgl_kernel_npu.operators.attention.kda import (
    chunk_kda_fwd,
    fused_kda_gate,
    kda_target_verify,
)
from sgl_kernel_npu.operators.mamba import causal_conv1d

from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    ragged_verify_dense_scatter_indices,
)
from sglang.srt.layers.attention.linear.kda_tp import KdaTPBatch, lazy_kda_verify
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

logger = logging.getLogger(__name__)

_LOG2_E = math.log2(math.e)

_CCE_LOAD_ATTEMPTED = False

# Default shared-library candidates for the CCE FlashKDA v19 prefill operator.
# The shared drop directory mirrors the layout of the other NPU CCE operators
# in this tree (see mega_kda_cce._DEFAULT_SO_CANDIDATES). The library is
# intentionally NOT resolved from the ``sgl_kernel_npu`` install tree.
_DEFAULT_SO_CANDIDATES = (
    "/mnt/share/fy/flash-kda-ascend-cce/libflash_kda_cce.so",
    "/Workspace/flash-kda-ascend-cce/libflash_kda_cce.so",
)


def _search_paths() -> list[str]:
    """Candidate ``libflash_kda_cce.so`` paths to load, in priority order.

    The drop-in ``.so`` is resolved only from ``_DEFAULT_SO_CANDIDATES``; there
    is no environment-variable override for this operator.
    """
    candidate = os.environ.get("SGLANG_GLM_FLASH_KDA_SO", "").strip()
    if candidate:
        return [candidate]
    return list(_DEFAULT_SO_CANDIDATES)


def _env_switch(name: str, default: bool = True) -> bool:
    """An on/off switch of the environment; unset keeps ``default``."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "off", "no")


# The prefill path's second spared copy, next to the conv writing q, k, v (SGL_KDA_CONV_QKV_OUT,
# _conv_qkv_out below).  It is bit-exact -- the operator sees the same bytes either way --; "0" in the
# environment restores the earlier code path.
#   SGL_KDA_SPARSE_CONV_STATE: what causal_conv1d is handed, built once per forward by its first KDA
#     layer: the conv state of the batch's requests instead of the whole pool's, before and after the op
#     (_ConvStateRows), the initial-state flags as int64 (_initial_state_flags).  The forward metadata
#     carries an int64 query_start_loc once per forward as well (wants_int64_query_start_loc), which the
#     conv takes as it is.
_SPARSE_CONV_STATE = _env_switch("SGL_KDA_SPARSE_CONV_STATE")


def _arange(aranges: dict, first: int, last: int, device, dtype=torch.int64) -> torch.Tensor:
    """``torch.arange(first, last)`` in ``dtype`` on ``device``, cached in ``aranges``."""
    key = ("arange", first, last, dtype, device)
    value = aranges.get(key)
    if value is None:
        value = torch.arange(first, last, dtype=dtype, device=device)
        aranges[key] = value
    return value


def _scalar(scalars: dict, value: int, dtype, device) -> torch.Tensor:
    """A 0-dim tensor holding ``value`` on ``device``, cached in ``scalars`` (the dict of _arange)."""
    key = ("scalar", value, dtype, device)
    tensor = scalars.get(key)
    if tensor is None:
        tensor = torch.tensor(value, dtype=dtype, device=device)
        scalars[key] = tensor
    return tensor


def _tensor_stamp(tensor: torch.Tensor) -> tuple:
    """What tells a tensor's contents apart between two forwards.

    Its storage, its shape and its version counter, which every in-place write
    bumps.  A tensor made under ``torch.inference_mode`` has no counter: None
    then (the forward metadata is a new object per forward all the same).
    """
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return (tensor.data_ptr(), tuple(tensor.shape), version)


class _ConvStateRows:
    """Rows of the prefill conv state in the NPU pool, for one forward.

    The AscendC causal_conv1d takes ``conv_states`` as a contiguous
    ``[slots, kernel_size - 1, dim]`` buffer that it reads and rewrites in
    place, every slot from its first row.  The pool is
    ``[slots, window, dim]`` with those rows at the END of the window (the
    leading rows are the speculative one, memory_pool_npu._init_npu_conv_state),
    so the pool itself is not that buffer.

    Every KDA layer of a forward works on the same requests, so the first one
    builds this and the rest reuse it.  ``rows`` names, in the pool seen as
    ``[slots * window, dim]``, the ``kernel_size - 1`` rows of every request:
    the layer gathers them into the compact buffer, hands the op
    ``kernel_rows`` as its cache_indices (row ``i`` of the buffer is request
    ``i``) and copies the buffer back to the same rows.  The op reads and
    writes only the slots that cache_indices name, so the requests see and
    leave the state they would with the whole pool copied out and back -- at
    ``kernel_size - 1`` rows per request instead of the whole pool.
    Slot 0 is the padding sink of the state pools (state_pool_io.py): a padded
    request (-1) is read from slot 0, skipped by the op through its -1 row and
    written back to slot 0, unchanged.
    """

    __slots__ = ("rows", "kernel_rows")

    def __init__(
        self,
        cache_indices: torch.Tensor,
        window: int,
        state_len: int,
        aranges: dict,
    ):
        device = cache_indices.device
        # In int32: slots * window is far below 2^31, the gather and the scatter
        # take the rows as they are, and int64 would be a cast more (clamp, addcmul,
        # cast) that costs more than it saves.
        window_s = _scalar(aranges, window, torch.int32, device)
        tail = _arange(aranges, window - state_len, window, device, torch.int32)
        self.rows = torch.addcmul(
            tail, cache_indices.to(torch.int32).clamp_min(0)[:, None], window_s
        ).reshape(-1)
        # Not in place: the arange is cached and the next forward uses it again.
        kernel_rows = _arange(aranges, 0, cache_indices.shape[0], device)
        self.kernel_rows = kernel_rows.masked_fill(cache_indices < 0, -1)


_CONV_QKV_OUT_SUPPORTED: Optional[bool] = None


def _conv_qkv_out_supported() -> bool:
    """Whether the causal_conv1d operator loaded here takes y_groups (its torch schema says so)."""
    global _CONV_QKV_OUT_SUPPORTED
    if _CONV_QKV_OUT_SUPPORTED is None:
        try:
            schema = str(torch.ops.npu.causal_conv1d.default._schema)
        except (AttributeError, RuntimeError):  # no such overload: an operator package without it
            schema = ""
        _CONV_QKV_OUT_SUPPORTED = "y_groups" in schema
    return _CONV_QKV_OUT_SUPPORTED


def _conv_qkv_out(layer: RadixLinearAttention) -> bool:
    """Whether the prefill conv writes q, k and v one after another (y_groups=3 of causal_conv1d).

    With y_groups 3 the operator's y is [3, T, dim / 3], q, k and v each contiguous, where the default
    y is [T, dim], which the caller slices and copies three times (the three Slice kernels after the conv).
    It takes an operator that knows the argument (a sgl_kernel_npu whose causal_conv1d has y_groups in
    its schema; an older one keeps the default y), q, k and v equal thirds of the conv's channels, and
    one third a whole number of 32-byte blocks (16 elements).  SGL_KDA_CONV_QKV_OUT overrides the choice:
    0 (off, no) the default y, 1 (on, yes) the grouped one -- an error where the operator does not know it.
    """
    setting = os.environ.get("SGL_KDA_CONV_QKV_OUT", "").strip().lower()
    if setting in ("0", "false", "off", "no"):
        return False
    if setting in ("1", "true", "on", "yes"):
        if not _conv_qkv_out_supported():
            raise RuntimeError(
                "SGL_KDA_CONV_QKV_OUT=1 takes a sgl_kernel_npu whose causal_conv1d has y_groups"
            )
        return True
    return _conv_qkv_out_supported() and (
        layer.q_dim == layer.k_dim == layer.v_dim
        and layer.q_dim % 16 == 0
        and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim
    )


def _has_cce_flash_kda() -> bool:
    """Whether the CCE FlashKDA v19 op is available and enabled."""
    global _CCE_LOAD_ATTEMPTED
    if os.environ.get("SGL_KDA_PREFILL_BACKEND", "auto").strip().lower() == "ascendc":
        return False
    if os.environ.get("SGL_KDA_FWD_IMPL", "").strip().lower() == "ascendc":
        return False
    cce_ns = getattr(torch.ops, "cce", None)
    if cce_ns is not None and hasattr(cce_ns, "flash_kda_fwd"):
        return True
    if _CCE_LOAD_ATTEMPTED:
        return False
    _CCE_LOAD_ATTEMPTED = True
    try:
        for so_path in _search_paths():
            if not os.path.isfile(so_path):
                continue
            try:
                torch.ops.load_library(so_path)
            except Exception:
                continue
            cce_ns = getattr(torch.ops, "cce", None)
            if cce_ns is not None and hasattr(cce_ns, "flash_kda_fwd"):
                return True
    except Exception:
        return False
    return False


def _cce_flash_kda_extend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_initial_state: Optional[torch.Tensor] = None,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: float,
    lower_bound: float = -5.0,
    beta_preactivated: bool = False,
    gate_preactivated: bool = False,
    skip_qk_l2norm: bool = False,
    inplace_final_state: bool = True,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Thin keyword wrapper around torch.ops.cce.flash_kda_fwd (Scheme B)."""
    if gate_preactivated:
        a_log_c = None
        dt_bias_c = None
    else:
        # The raw op is forward-only and rejects tensors that require grad, so
        # detach the model parameters before normalizing their layouts.
        a_log_c = a_log.detach().float().reshape(-1).contiguous()
        dt_bias_c = (
            dt_bias.detach()
            .float()
            .reshape(v.shape[2], v.shape[-1])
            .contiguous()
        )
    with torch.no_grad():
        out, _ = torch.ops.cce.flash_kda_fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.to(torch.bfloat16).contiguous(),
            beta.to(torch.bfloat16).contiguous(),
            a_log_c,
            dt_bias_c,
            float(scale),
            float(lower_bound),
            ssm_states,
            query_start_loc.contiguous(),
            cache_indices.contiguous(),
            has_initial_state.contiguous() if has_initial_state is not None else None,
            bool(inplace_final_state),
            False,
            None,
            0,
            bool(beta_preactivated),
            bool(gate_preactivated),
            bool(skip_qk_l2norm),
            None,
            track_state,
            track_chunk_idx.contiguous() if track_chunk_idx is not None else None,
            None,
        )
    return out


class _AscendKDAExtendKernel:
    """Ascend KDA prefill kernel backed by CCE FlashKDA (Scheme B) with AscendC fallback."""

    uses_state_checkpoints: bool = False
    # causal_conv1d casts query_start_loc to int64 in its torch adapter; with
    # this on, the forward metadata has that copy once per forward instead.
    wants_int64_query_start_loc: bool = True
    supports_track_state_snapshot: bool = True
    supports_safe_gate: bool = True

    @staticmethod
    def can_use_cce_fused(head_k_dim: int, head_v_dim: int) -> bool:
        return head_k_dim == 128 and head_v_dim == 128 and _has_cce_flash_kda()

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        has_initial_state: Optional[torch.Tensor] = None,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = False,
        return_intermediate_states: bool = False,
        track_state: Optional[torch.Tensor] = None,
        track_chunk_idx: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        track_ssm_h_src = kwargs.get("track_ssm_h_src")
        needs_h_snapshot = (
            return_intermediate_states
            and track_ssm_h_src is not None
            and track_ssm_h_src.numel() > 0
        )

        # Scheme B fast path: one fused CCE kernel, native paged state pool,
        # zero gather/scatter and zero D2H sync.
        if (
            self.can_use_cce_fused(q.shape[-1], v.shape[-1])
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and ssm_states.dtype in (torch.float32, torch.bfloat16)
            and not (needs_h_snapshot and track_state is None)
        ):
            if q.shape[2] != v.shape[2]:
                repeat = v.shape[2] // q.shape[2]
                q = q.repeat_interleave(repeat, dim=2)
                k = k.repeat_interleave(repeat, dim=2)

            gate_preactivated = A_log is None
            if not gate_preactivated and dt_bias is None:
                dt_bias = torch.zeros(
                    (v.shape[2], v.shape[-1]), dtype=torch.float32, device=q.device
                )

            num_seqs = query_start_loc.shape[0] - 1
            init_mask = (
                has_initial_state
                if (
                    has_initial_state is not None
                    and has_initial_state.numel() >= num_seqs
                )
                else None
            )

            out = _cce_flash_kda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                has_initial_state=init_mask,
                a_log=A_log,
                dt_bias=dt_bias,
                scale=k.shape[-1] ** -0.5,
                lower_bound=lower_bound if lower_bound is not None else -5.0,
                beta_preactivated=not beta_is_raw,
                gate_preactivated=gate_preactivated,
                skip_qk_l2norm=False,
                inplace_final_state=True,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
            )
            if return_intermediate_states:
                # The parent reads h_track_buf when it exists; the all-aligned
                # case reads the final state from the in-place pool.
                return out, None
            return out

        # Fallback: original AscendC path (non-128 dims, non-BF16, forced
        # AscendC, or a track batch whose single-point snapshot is unavailable).
        if beta_is_raw:
            beta = beta.float().sigmoid()
        if A_log is not None:
            if g.ndim == 3:
                g = g.unflatten(-1, (-1, q.shape[-1]))
            g = fused_kda_gate(
                g.flatten(-2),
                A_log,
                q.shape[-1],
                gate_bias=dt_bias,
                lower_bound=lower_bound,
            )

        chunk_size = 64
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        # chunk_kda_fwd accepts one initial state per logical sequence, while
        # SGLang owns a slot-indexed persistent pool. Gather the active slots in
        # canonical contiguous [N, H, V, K] layout and scatter final_state back.
        num_sequences = query_start_loc.shape[0] - 1
        source_indices = cache_indices[:num_sequences].to(torch.long)
        valid_state_mask = source_indices >= 0
        # Forward metadata may use -1 for a padded request.  index_select would
        # otherwise read the last cache slot and index_copy_ would overwrite it.
        # Slot 0 is a gather placeholder for that padded row; its computed result
        # is irrelevant because padded rows are filtered before state writeback.
        gather_indices = source_indices.clamp_min(0)
        initial_state = (
            ssm_states.index_select(0, gather_indices)
            .to(dtype=torch.float32)
            .contiguous()
        )
        scale = k.shape[-1] ** -0.5
        query_start_loc = query_start_loc.to(dtype=torch.int64).contiguous()

        outputs = chunk_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=query_start_loc,
            chunk_size=chunk_size,
            layout="BSND",
            safe_gate=False,
            use_gate_in_kernel=False,
            state_v_first=True,
            output_h=return_intermediate_states,
            # This is the explicit AscendC fallback; do not let the v19
            # auto dispatcher route it back to CCE.
            impl="ascendc",
        )
        out, final_state, chunk_states = outputs[0], outputs[1], outputs[10]
        valid_positions = valid_state_mask.nonzero(as_tuple=False).flatten()
        ssm_states.index_copy_(
            0,
            source_indices.index_select(0, valid_positions),
            final_state.index_select(0, valid_positions).to(dtype=ssm_states.dtype),
        )

        if return_intermediate_states:
            return out, chunk_states
        return out


class AscendKDAAttnBackend(KDAAttnBackend):
    """Ascend implementation of Kimi Delta Attention.

    The model, scheduler, metadata, and non-operator control flow stay in the
    shared KDA backend. This class contains only the layout and operator
    differences required by Ascend.

    Conv states use the GDN-style [layers, pool, window, channels] layout
    (transposed from the shared KDA backend's [channels, window]). The
    speculative window is extended by draft_tokens - 1 so that verify
    writes all draft token conv states directly into conv_states; after
    verify, conv_state_rollback reverts unaccepted tokens. This replaces
    the previous intermediate_conv_window snapshot + scatter scheme.
    """

    supports_speculative_conv_state_snapshots: bool = False

    def __init__(self, model_runner):
        super().__init__(model_runner)
        # The NPU pool is allocated as [layers, pool, window, channels]
        # (transposed from the shared KDA [channels, window]). Expose the
        # transposed shape so _init_track_conv_indices reads
        # conv_states_shape[-1] as the conv window length.
        conv_pool_shape = model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[
            0
        ].shape
        self.conv_states_shape = torch.Size(
            (
                *conv_pool_shape[:-2],
                conv_pool_shape[-1],
                conv_pool_shape[-2],
            )
        )
        self.kernel_dispatcher.extend_kernel = _AscendKDAExtendKernel()
        self.kda_tp_enabled = (
            not self.is_draft_worker and get_parallel().kda_tp_size > 1
        )
        if self.kda_tp_enabled:
            from sglang.srt.distributed.parallel_state import get_kda_tp_group
            from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
                prepare_kda_tp_modules,
            )

            self.kda_group = get_kda_tp_group()
            self.kda_tp_comm = self.kda_group.kda_tp_comm
            self.kda_batches: dict[int, KdaTPBatch] = {}
            self.kda_width = get_spec().speculative_num_draft_tokens or 1
            prepare_kda_tp_modules(model_runner.model, self.state_pool, self.kda_width)
            # Static inputs of the RC11 dispatch-signature check, read once
            # from the first KDA layer and the real pool so the signature the
            # ranks compare is the one the launch resolves.
            from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
                _kda_modules,
                _projection_in_nz,
            )

            first = _kda_modules(model_runner.model)[0]
            bundles = getattr(first.attn, "_megakda_weights", None)
            self.kda_tp_dispatch = {
                "num_heads": int(first.local_num_heads),
                "weight_nd": not (
                    bundles and _projection_in_nz(bundles[0].qkv_weight)
                ),
                "has_replayssm": self.kda_width > 1,
                "rec_state_is_bf16": self.state_pool.mamba_cache.temporal.dtype
                == torch.bfloat16,
            }
        # Per-forward caches of the prefill path. Prefill graphs are off in
        # the launch scripts, so capture -- and with it check_kda_tp_dispatch --
        # never runs before the first batch and cannot be their only init.
        self._conv_state_rows_cache = None
        self._initial_state_cache = None
        self._aranges = {}

    def check_kda_tp_dispatch(self, bucket: int):
        """RC11: agree on the kernel dispatch of a fused bucket before capture.

        Host collective (``all_gather_object`` over the KDA CPU group): only
        call it from a loop every rank executes identically, i.e. the graph
        runner's capture order, never from per-rank metadata preparation. A
        non-fused bucket never launches the in-kernel AllGather, so it is skipped.
        """
        comm = getattr(self, "kda_tp_comm", None)
        if comm is None or bucket * self.kda_width > comm.max_local_tokens:
            return
        comm.check_dispatch_consensus(bucket, self.kda_width, **self.kda_tp_dispatch)

        # The per-forward work of the prefill path (its _ConvStateRows, the
        # initial-state flags), the aranges and the scalars it reuses.
        self._conv_state_rows_cache = None
        self._initial_state_cache = None
        self._aranges = {}

    def _prepare_kda_owner(self, batch: ForwardBatch):
        # Neither touch CSA request ids nor infer padding from sequence length:
        # P=1 is legal. Replay plans may carry a fresh request in the same row.
        bs = batch.batch_size
        if bs == 0:
            # A planning pass can precede padding. The model sees only B > 0.
            self.forward_metadata = None
            return
        if bs not in self.kda_batches:
            self.kda_batches[bs] = KdaTPBatch(
                self.kda_group,
                self.state_pool,
                bs,
                self.kda_width,
                fused=(
                    self.kda_tp_comm is not None
                    and bs * self.kda_width <= self.kda_tp_comm.max_local_tokens
                ),
            )
        if self.kda_batches[bs].fused:
            # Mode B resolves slots inside the first KDA layer. Its commit reads
            # those descriptors, never a potentially stale planning-time view.
            self.forward_metadata = None
            return
        requests = batch.req_pool_indices[:bs]
        slots = self.req_to_token_pool.get_mamba_indices(requests)
        self.forward_metadata = ForwardMetadata(
            mamba_cache_indices=slots,
            query_start_loc=torch.arange(bs + 1, device=slots.device, dtype=torch.int32)
            * self.kda_width,
        )

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        if self.kda_tp_enabled:
            return self._prepare_kda_owner(forward_batch)
        return super().init_forward_metadata_out_graph(forward_batch, in_capture)

    def init_forward_metadata(self, forward_batch):
        if self.kda_tp_enabled:
            return self._prepare_kda_owner(forward_batch)
        return super().init_forward_metadata(forward_batch)

    def kda_tp_batch(self, batch: ForwardBatch, layer_id: int) -> KdaTPBatch:
        # Resolve u inside the graph. A replay can change every request without
        # changing B, including the preplanned replay path.
        bs = batch.batch_size
        rows = self.kda_batches[bs]
        if self.state_layer_indices[layer_id] == 0:
            if self.kda_width > 1:
                if (
                    not batch.forward_mode.is_target_verify()
                    or batch.spec_info.draft_token_num != self.kda_width
                    or batch.spec_info.topk != 1
                ):
                    raise ValueError(
                        "KDA lazy replay requires the configured NEXTN chain"
                    )
            elif not batch.forward_mode.is_decode():
                raise ValueError("Non-speculative KDA TP requires single-token decode")
            req = batch.req_pool_indices[:bs]
            positions = batch.seq_lens[:bs]
            ep_rows = None
            if req.device.type == "npu":
                from .kda_tp_refresh import try_refresh

                ep_rows = try_refresh(rows, req, self.req_to_token_pool, positions)
            if ep_rows is None:
                from sglang.srt.model_executor.kda_batch import kda_valid_rows

                rows.refresh(
                    req, self.req_to_token_pool.get_mamba_indices(req), positions
                )
                ep_rows = kda_valid_rows(batch, bs * self.kda_width)
            batch.kda_valid_rows = ep_rows
        return rows

    def forward_megakda_tp(self, layer, rows, hidden_states):
        from sglang.srt.hardware_backend.npu.attention.megakda_tp import run_megakda_tp

        return run_megakda_tp(
            self.kda_tp_comm,
            layer,
            self.state_layer_cache(layer.layer_id),
            rows,
            hidden_states,
        )

    def commit_kda_tp(self, bucket, accept_lens, width):
        if width != self.kda_width or bucket not in self.kda_batches:
            raise RuntimeError("No matching KDA verify bucket for acceptance")
        self.kda_batches[bucket].commit(accept_lens)

    def _conv_state_rows(
        self, conv_states: torch.Tensor, cache_indices: torch.Tensor, state_len: int
    ) -> _ConvStateRows:
        """The forward's _ConvStateRows, built by its first KDA layer.

        Every KDA layer of a forward has the same requests and the same pool
        window, and the forward metadata is a new object for every forward
        (init_forward_metadata), so that object tells the layers apart.  The
        slot ids go in as well: a metadata that hands out the same tensor with
        other contents, as a graph replay's static buffer would, builds again.
        """
        window = conv_states.shape[1]
        # Compared with ``is``: the metadata's == compares its tensors.
        ids = _tensor_stamp(cache_indices) + (window, state_len)
        cached = self._conv_state_rows_cache
        if (
            cached is None
            or cached[0] is not self.forward_metadata
            or cached[1] != ids
        ):
            cached = (
                self.forward_metadata,
                ids,
                _ConvStateRows(cache_indices, window, state_len, self._aranges),
            )
            self._conv_state_rows_cache = cached
        return cached[2]

    def _initial_state_flags(
        self, prefix_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``prefix_lens > 0`` as bool and as int64, built once per forward.

        Every KDA layer hands the same flags of the same requests to the
        attention kernel (bool) and to causal_conv1d, whose wrapper casts them
        to int64 itself -- one comparison and one cast per layer otherwise.
        Keyed like _conv_state_rows.
        """
        ids = _tensor_stamp(prefix_lens)
        cached = self._initial_state_cache
        if (
            cached is None
            or cached[0] is not self.forward_metadata
            or cached[1] != ids
        ):
            has_initial_state = prefix_lens > 0
            cached = (
                self.forward_metadata,
                ids,
                has_initial_state,
                has_initial_state.to(torch.int64),
            )
            self._initial_state_cache = cached
        return cached[2], cached[3]

    def _get_conv_weights_t(
        self, layer: RadixLinearAttention, dtype: torch.dtype
    ) -> torch.Tensor:
        """Transposed conv weights [width, dim], cached on the layer.

        The NPU causal_conv1d CANN op expects weight as [width, dim]
        (transposed from layer.conv_weights [dim, width]) and requires
        weight dtype to match the input. KDA keeps conv_weights in FP32
        while inputs/conv_states are BF16, so the cached FP32 transpose is
        cast to the caller's dtype here.
        """
        w = getattr(layer, "_conv_weights_t", None)
        if w is None:
            w = layer.conv_weights.transpose(0, 1).contiguous().to(dtype)
            layer._conv_weights_t = w
        return w

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Run KDA decode against the native channel-first Ascend cache."""
        assert isinstance(mixed_qkv, torch.Tensor)
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        metadata = getattr(forward_batch, "kda_rows", self.forward_metadata)
        query_start_loc = metadata.query_start_loc
        cache_indices = metadata.mamba_cache_indices

        # setting activation_mode to 1 means using SiLU activation after conv.
        qkv = causal_conv1d(
            mixed_qkv.contiguous(),
            self._get_conv_weights_t(layer, mixed_qkv.dtype),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )

        if self.kernel_dispatcher.supports_packed_decode:
            assert qkv.shape[0] == cache_indices.shape[0], (
                "KDA packed decode requires one token per sequence (T=1): "
                f"got {qkv.shape[0]} tokens for {cache_indices.shape[0]} requests."
            )
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                replayssm_d=layer_cache.replayssm_d,
                replayssm_k=layer_cache.replayssm_k,
                replayssm_g=layer_cache.replayssm_g,
                replayssm_write_pos=getattr(
                    self.forward_metadata, "replayssm_write_pos", None
                ),
                replayssm_force_flush=getattr(
                    self.forward_metadata, "replayssm_force_flush", None
                ),
            )
        else:
            q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
            q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
            k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
            v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)
            core_attn_out = self.kernel_dispatcher.decode(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                lower_bound=layer.lower_bound,
            )

        self._track_mamba_state_decode(
            forward_batch,
            conv_states,
            ssm_states,
            cache_indices,
            layer.layer_id,
        )
        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Run Ascend prefill without changing the shared KDA backend."""
        assert isinstance(mixed_qkv, torch.Tensor)
        # Empty (DP-padded) batch: no verify/extend tokens to process.  Return
        # the ``[1, T, num_v_heads, head_v_dim]`` shape
        # ``RadixLinearAttention.forward`` expects instead of feeding a 0-row
        # tensor to the conv/SSM kernels (which reject empty input).  Zeros, not
        # empty: the row is padded/broadcast through the downstream DP-MoE
        # collectives, where uninitialised memory would poison the other ranks.
        if mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_zeros(
                (1, 0, layer.num_v_heads, layer.head_v_dim)
            )
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        cache = self.state_layer_cache(layer.layer_id)
        conv_states = cache.conv[0]
        ssm_states = cache.temporal

        if forward_batch.extend_prefix_lens is None:
            raise RuntimeError(
                "extend_prefix_lens cannot be None in non-TARGET_VERIFY mode."
            )
        if _SPARSE_CONV_STATE:
            # Once per forward, not once per layer.
            has_initial_state, conv_has_initial_state = self._initial_state_flags(
                forward_batch.extend_prefix_lens
            )
        else:
            has_initial_state = conv_has_initial_state = (
                forward_batch.extend_prefix_lens > 0
            )

        if self.forward_metadata.has_mamba_track_mask:
            mixed_qkv_to_track = mixed_qkv[self.forward_metadata.track_conv_indices]
            conv_states[self.forward_metadata.conv_states_mask_indices] = (
                mixed_qkv_to_track
            )

        from sglang.srt.hardware_backend.npu.attention.kda_prefill_state import (
            prefill_conv_window,
        )

        kernel_size = layer.conv_weights.shape[-1]
        state_len = kernel_size - 1
        dim = conv_states.shape[-1]
        state_rows = None
        if (
            _SPARSE_CONV_STATE
            and conv_states.is_contiguous()
            and 0 < state_len <= conv_states.shape[1]
            and not get_disagg().kda_direct
        ):
            # Only the requests' rows of the pool, in and out (_ConvStateRows).  The pool is this
            # process's own here; with kda_direct the decode side reads other rows of the pool while
            # the prefill goes on, and prefill_conv_window hands the op a batch of its own instead.
            state_rows = self._conv_state_rows(conv_states, cache_indices, state_len)
            pool_rows = conv_states.view(-1, dim)
            conv_states_for_prefill = pool_rows.index_select(0, state_rows.rows).view(
                -1, state_len, dim
            )
            conv_cache_indices = state_rows.kernel_rows
            conv_window = nullcontext((conv_states_for_prefill, conv_cache_indices))
        else:
            # The op takes a contiguous [slots, state_len, dim] buffer, which the last rows of the
            # pool's window are not: as the code without this change has it (the whole pool's, out and
            # back; with kda_direct the requests' rows).
            conv_window = prefill_conv_window(conv_states, cache_indices, state_len)
        query_start_loc_i64 = self.forward_metadata.query_start_loc_i64
        # y_groups 3: the conv writes q, k and v one after another, each contiguous.  An operator package
        # that does not know the argument gets the call without it and writes [T, dim], as ever.
        qkv_out = _conv_qkv_out(layer)
        with conv_window as (conv_states_for_prefill, conv_cache_indices):
            mixed_qkv = causal_conv1d(
                mixed_qkv.contiguous(),
                self._get_conv_weights_t(layer, mixed_qkv.dtype),
                conv_states=conv_states_for_prefill,
                bias=layer.bias,
                query_start_loc=(
                    query_start_loc if query_start_loc_i64 is None else query_start_loc_i64
                ),
                cache_indices=conv_cache_indices,
                has_initial_state=conv_has_initial_state,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=0,
                **({"y_groups": 3} if qkv_out else {}),
            )
            if state_rows is not None:
                pool_rows.index_copy_(
                    0, state_rows.rows, conv_states_for_prefill.view(-1, dim)
                )
        if qkv_out:
            # The conv wrote [3, T, H, D]: q, k, v each contiguous, no slice and copy.
            qkv = mixed_qkv.view(3, -1, layer.num_v_heads, layer.head_v_dim)
            q, k, v = (part.unsqueeze(0) for part in qkv.unbind(0))
        else:
            q, k, v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
            q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
            k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
            v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)
        use_cce_fused = self._can_use_cce_fused_extend(layer)
        g, beta, extend_A_log, extend_dt_bias = self._prepare_extend_gate_inputs(
            layer, a, b
        )
        track_ssm = self.forward_metadata.has_mamba_track_mask
        track_ssm_h_src = (
            self.forward_metadata.track_ssm_h_src if track_ssm else None
        )
        track_chunk_idx = self.forward_metadata.track_chunk_idx

        h_track_buf = None
        if (
            track_ssm
            and use_cce_fused
            and track_chunk_idx is not None
            and track_ssm_h_src is not None
            and track_ssm_h_src.numel() > 0
            and getattr(
                self.kernel_dispatcher.extend_kernel,
                "supports_track_state_snapshot",
                False,
            )
        ):
            h_track_buf = torch.empty(
                (track_chunk_idx.shape[0], *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )

        core_attn_out = self.kernel_dispatcher.extend(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            has_initial_state=has_initial_state,
            A_log=extend_A_log,
            dt_bias=extend_dt_bias,
            lower_bound=layer.lower_bound,
            beta_is_raw=use_cce_fused,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            is_spec_decode=forward_batch.forward_mode.is_draft_extend_v2(),
            return_intermediate_states=track_ssm,
            track_ssm_h_src=track_ssm_h_src,
            track_state=h_track_buf,
            track_chunk_idx=(track_chunk_idx if h_track_buf is not None else None),
        )

        if track_ssm:
            core_attn_out, h = core_attn_out
            self._track_mamba_state_extend(
                forward_batch,
                h,
                ssm_states,
                self.forward_metadata,
                h_track_buf=h_track_buf,
            )
        return core_attn_out

    def _can_use_cce_fused_extend(self, layer: RadixLinearAttention) -> bool:
        return _AscendKDAExtendKernel.can_use_cce_fused(
            layer.head_k_dim, layer.head_v_dim
        )

    def _prepare_extend_gate_inputs(
        self,
        layer: RadixLinearAttention,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Prepare gate/beta for Ascend prefill; CCE fuses activation in-kernel."""
        if g.ndim == 3:
            g = g.unflatten(-1, (-1, layer.head_k_dim))

        if self._can_use_cce_fused_extend(layer):
            if layer.lower_bound is not None:
                # Safe gate and beta sigmoid are fused inside the CCE kernel.
                return g, beta, layer.A_log, layer.dt_bias
            # Standard softplus gate stays outside; beta sigmoid is fused.
            preactivated_g = fused_kda_gate(
                g.flatten(-2),
                layer.A_log,
                layer.head_k_dim,
                gate_bias=layer.dt_bias,
                lower_bound=None,
            )
            return preactivated_g, beta, None, None

        preactivated_g = fused_kda_gate(
            g.flatten(-2),
            layer.A_log,
            layer.head_k_dim,
            gate_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
        )
        return preactivated_g, beta.float().sigmoid(), None, None

    def forward_megakda_verify(self, layer, forward_batch, raw_hidden, weights):
        """Opt-in GLM full-fragment verify; returns rank-local [T, hidden]."""
        from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
            run_megakda_verify,
        )

        return run_megakda_verify(self, layer, forward_batch, raw_hidden, weights)

    def _forward_target_verify(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Keep arbitrary NEXTN widths on the same lazy ring as native CCE."""
        rows = getattr(forward_batch, "kda_rows", None)
        if rows is not None:
            cache = self.state_layer_cache(layer.layer_id)
            return lazy_kda_verify(
                layer,
                cache,
                rows.slots,
                rows.pending,
                rows.width,
                mixed_qkv,
                a,
                b,
                indices=rows.replay_gather(cache.replayssm_rawk),
            )
        metadata = self.forward_metadata
        seq_len = mixed_qkv.shape[0]
        query_start_loc = metadata.query_start_loc
        cache_indices = metadata.mamba_cache_indices

        cache = self.state_layer_cache(layer.layer_id)
        intermediate_state = cache.intermediate_ssm
        if intermediate_state is None:
            raise RuntimeError(
                "Ascend KDA target verify requires speculative Mamba scratch."
            )

        draft_token_num = forward_batch.spec_info.draft_token_num
        batch_size = query_start_loc.shape[0] - 1
        num_dense_tokens = batch_size * draft_token_num
        # DP attention pads every rank to the same batch shape, so a rank with
        # no real work arrives here with ``query_start_loc == [0]`` -> batch_size
        # 0 and zero dense tokens.  The dense ``view(batch_size, draft_token_num,
        # -1)`` and every kernel below need at least one token, so return the
        # empty output (the ``[1, T, num_v_heads, head_v_dim]`` shape
        # ``RadixLinearAttention.forward`` expects) without touching the kernels.
        if num_dense_tokens == 0:
            return mixed_qkv.new_zeros(
                (1, seq_len, layer.num_v_heads, layer.head_v_dim)
            )
        ragged_layout = forward_batch.ragged_verify_layout
        if ragged_layout is None and seq_len == num_dense_tokens:
            dense_token_indices = None
            dense_qkv = mixed_qkv.view(batch_size, draft_token_num, -1)
            dense_a = a
            dense_b = b
        else:
            dense_token_indices = ragged_verify_dense_scatter_indices(
                query_start_loc=query_start_loc,
                seq_len=seq_len,
                draft_token_num=draft_token_num,
            )
            dense_qkv = self._scatter_tokens_to_dense(
                mixed_qkv, dense_token_indices, num_dense_tokens
            ).view(batch_size, draft_token_num, -1)
            dense_a = self._scatter_gate_to_dense(
                a, dense_token_indices, num_dense_tokens
            )
            dense_b = self._scatter_gate_to_dense(
                b, dense_token_indices, num_dense_tokens
            )

        intermediate_indices = self.verify_intermediate_state_indices[:batch_size]
        conv_states = cache.conv[0]
        num_accepted_tokens = torch.full(
            (batch_size,),
            draft_token_num,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )
        dense_query_start_loc = torch.arange(
            0,
            num_dense_tokens + 1,
            step=draft_token_num,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )
        processed_qkv = causal_conv1d(
            dense_qkv.reshape(num_dense_tokens, -1).contiguous(),
            self._get_conv_weights_t(layer, mixed_qkv.dtype),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=dense_query_start_loc,
            cache_indices=cache_indices[:batch_size],
            num_accepted_tokens=num_accepted_tokens,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )
        q, k, v = processed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        # Activate the forget gate and beta in FP32 before entering the
        # recurrent kernel to match the checkpoint's verify contract.
        # This stays in the Ascend backend so shared/GPU model code is unchanged.
        if dense_a.ndim == 3:
            dense_a = dense_a.unflatten(-1, (-1, layer.head_k_dim))
        preactivated_a = fused_kda_gate(
            dense_a.flatten(-2),
            layer.A_log,
            layer.head_k_dim,
            gate_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
        )
        preactivated_b = dense_b.float().sigmoid()
        out = kda_target_verify(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            a=preactivated_a,
            b=preactivated_b,
            initial_state_source=cache.temporal,
            initial_state_indices=cache_indices[:batch_size],
            intermediate_states_buffer=intermediate_state,
            intermediate_state_indices=intermediate_indices,
            cache_steps=draft_token_num,
            gates_are_preactivated=True,
        )
        if dense_token_indices is None:
            return out
        padded_out = out.new_zeros(1, num_dense_tokens + 1, *out.shape[2:])
        padded_out[:, :num_dense_tokens] = out
        return padded_out[:, dense_token_indices]

    @staticmethod
    def _scatter_tokens_to_dense(
        value: torch.Tensor,
        dense_token_indices: torch.Tensor,
        num_dense_tokens: int,
    ) -> torch.Tensor:
        dense = value.new_zeros((num_dense_tokens + 1, *value.shape[1:]))
        dense.index_copy_(0, dense_token_indices, value)
        return dense[:num_dense_tokens]

    @classmethod
    def _scatter_gate_to_dense(
        cls,
        value: torch.Tensor,
        dense_token_indices: torch.Tensor,
        num_dense_tokens: int,
    ) -> torch.Tensor:
        has_leading_singleton = value.ndim >= 2 and value.shape[0] == 1
        token_value = value.squeeze(0) if has_leading_singleton else value
        dense = cls._scatter_tokens_to_dense(
            token_value, dense_token_indices, num_dense_tokens
        )
        return dense.unsqueeze(0) if has_leading_singleton else dense


class AscendKDAHybridLinearAttnBackend:
    """KDA-specific hybrid backend with strided destination state mover.

    ``AscendHybridLinearAttnBackend`` uses ``move_intermediate_cache`` which
    assumes a contiguous destination layout. KDA's temporal SSM state on NPU
    is transposed (-1, -2) and requires the strided variant
    ``move_intermediate_cache_kda`` to preserve correct (V, K) indexing.

    This class overrides only ``update_mamba_state_after_mtp_verify`` to
    substitute the KDA-aware mover; the rest of the hybrid behaviour is
    inherited unchanged.
    """

    def __new__(cls, *args, **kwargs):
        # Delay importing AscendHybridLinearAttnBackend to avoid circular deps.
        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend as _Base,
        )

        # Dynamically create a subclass of _Base with our override.
        class _AscendKDAHybrid(_Base):
            @property
            def megakda_pending_accept(self):
                """Per-request accept count of the previous verify round.

                The fused lazy ReplaySSM replays exactly these steps inside the
                next launch, so this is the only state that has to cross the
                commit boundary. None until the first commit after prefill.
                """
                return getattr(self, "_megakda_pending_accept", None)

            def _megakda_set_pending_accept(self, accept_lens, n):
                pending = getattr(self, "_megakda_pending_accept", None)
                if pending is None or pending.numel() < n:
                    pending = torch.zeros(
                        max(n, 1), dtype=torch.int32, device=accept_lens.device
                    )
                    self._megakda_pending_accept = pending
                pending[:n].copy_(accept_lens.to(torch.int32))

            def _megakda_commit_replayssm(
                self,
                *,
                mamba_caches,
                state_indices_tensor,
                last_correct_step_indices,
                request_number,
            ):
                """Record the replay length for the next launch.

                Steady state stops here: the next verify launch folds these
                steps for free, so this is the whole cost of a commit round.
                """
                accept_lens = (last_correct_step_indices + 1).to(torch.int32)
                self._megakda_set_pending_accept(accept_lens, request_number)

            def update_mamba_state_after_mtp_verify(
                self,
                last_correct_step_indices,
                mamba_track_indices,
                mamba_steps_to_track,
                model,
                req_pool_indices=None,
                state_slots=None,
            ):
                from sgl_kernel_npu.operators.mamba import (
                    conv_state_rollback,
                    move_intermediate_cache_kda,
                    speculative_state_scatter,
                )

                del req_pool_indices
                request_number = last_correct_step_indices.shape[0]

                if state_slots is None:
                    state_slots = self.forward_state_slots(
                        request_number, mamba_track_indices
                    )
                state_indices_tensor = state_slots.working[:request_number]
                # Checkpoints go to the slots the same forward resolved.
                if mamba_track_indices is not None:
                    assert state_slots.track is not None
                    mamba_track_indices = state_slots.track[:request_number]

                mamba_caches = self.linear_attn_backend.state_pool.get_speculative_mamba2_params_all_layers()

                conv_states = mamba_caches.conv[0]
                ssm_states = mamba_caches.temporal
                intermediate_state_cache = mamba_caches.intermediate_ssm
                if intermediate_state_cache is None and getattr(
                    mamba_caches, "replayssm_rawv", None
                ) is not None:
                    pool = self.linear_attn_backend.state_pool
                    if getattr(pool, "megakda_lazy_pending", None) is not None:
                        from .megakda_lazy import commit

                        commit(
                            pool,
                            state_indices_tensor,
                            last_correct_step_indices,
                            from_step=True,
                        )
                        return
                    # Fused lazy ReplaySSM: the verify launch already wrote the
                    # committed state and the ring, so there is no snapshot to
                    # gather and no fold to run. Record the length only.
                    self._megakda_commit_replayssm(
                        mamba_caches=mamba_caches,
                        state_indices_tensor=state_indices_tensor,
                        last_correct_step_indices=last_correct_step_indices,
                        request_number=request_number,
                    )
                    return
                dst_indices_tensor = state_indices_tensor.to(torch.int32)
                src_indices_tensor = torch.arange(
                    dst_indices_tensor.shape[0],
                    device=dst_indices_tensor.device,
                    dtype=torch.int32,
                )
                last_steps = last_correct_step_indices.to(torch.int32)

                move_intermediate_cache_kda(
                    ssm_states,
                    intermediate_state_cache,
                    dst_indices_tensor,
                    src_indices_tensor,
                    last_steps,
                    h_block_size=1,
                )
                draft_token_num = intermediate_state_cache.shape[2]
                has_conv_snapshots = getattr(
                    self.linear_attn_backend,
                    "supports_speculative_conv_state_snapshots",
                    False,
                )
                if has_conv_snapshots:
                    intermediate_conv_window_cache = (
                        mamba_caches.intermediate_conv_window[0]
                    )
                    speculative_state_scatter(
                        conv_states,
                        intermediate_conv_window_cache,
                        dst_indices_tensor,
                        src_indices_tensor,
                        last_steps,
                    )
                if mamba_track_indices is not None:
                    assert mamba_steps_to_track is not None
                    mamba_track_indices = mamba_track_indices.to(torch.int32)
                    mamba_steps_to_track = mamba_steps_to_track.to(torch.int32)

                    move_intermediate_cache_kda(
                        ssm_states,
                        intermediate_state_cache,
                        mamba_track_indices,
                        src_indices_tensor,
                        mamba_steps_to_track,
                        h_block_size=1,
                    )

                    if has_conv_snapshots:
                        speculative_state_scatter(
                            conv_states,
                            intermediate_conv_window_cache,
                            mamba_track_indices,
                            src_indices_tensor,
                            mamba_steps_to_track,
                        )
                    else:
                        # No-op self-copy for non-tracked entries so we never run
                        # bool-mask indexing (aten::nonzero) or a host numel check.
                        track_mask = mamba_steps_to_track >= 0
                        src_slots = torch.where(
                            track_mask, dst_indices_tensor, mamba_track_indices
                        )
                        conv_states[:, mamba_track_indices] = conv_states[:, src_slots]

                if not has_conv_snapshots:
                    if dst_indices_tensor.numel() > 0:
                        conv_state_rollback(
                            conv_states,
                            dst_indices_tensor,
                            last_steps,
                            draft_token_num,
                        )

                    if (
                        mamba_track_indices is not None
                        and mamba_track_indices.numel() > 0
                    ):
                        conv_state_rollback(
                            conv_states,
                            mamba_track_indices,
                            mamba_steps_to_track,
                            draft_token_num,
                        )

                return

        return _AscendKDAHybrid(*args, **kwargs)
