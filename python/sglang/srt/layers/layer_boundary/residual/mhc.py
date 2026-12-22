# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Hyper-connection residual streams."""

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.kernels.ops.layernorm.mhc import hc_contract, hc_expand
from sglang.srt.layers.layer_boundary.facts import ReadFacts, UpdateFacts
from sglang.srt.layers.layer_boundary.residual import LayerResidualOps
from sglang.srt.runtime_context import get_parallel


@dataclass
class MHCState:
    """A layer's residual as hyper-connection streams: the residual is hc_mult
    streams, a stage's output is written in with hc_post and the next stage's
    input read with hc_pre and the norm. A read produces the h_res / h_post the
    next write-back consumes; they move with the tokens. ``residual_ops()``
    gives the reads and updates the layer's two stages declare. Parameters
    belong to the owning layer; this state only holds scratch shared across
    communication stages."""

    hc_mult: int
    hc_attn_pre: Callable
    hc_ffn_pre: Callable
    hc_post: Callable
    hc_ffn_post_pre: Optional[Callable] = None
    # NPU fused mHC-post + iHC-pre + FFN-norm for a layer whose FFN uses iHC
    # (attn=mHC, ffn=iHC). Returns (hidden_states, residual, h_post) with the
    # norm already applied, or None to fall back to the serial hc_post/ffn_pre
    # + out_norm chain.
    mix_mhc_post_ihc_pre: Optional[Callable] = None
    # NPU fused iHC-post + full mHC-pre for a deferred FFN write-back,
    # consumed by the next layer's attention read (attn=mHC, ffn=iHC).
    hc_attn_post_pre: Optional[Callable] = None
    # Defer this layer's FFN write-back to the next layer's attention read.
    defer_ffn_post: bool = False
    # The last layer's write-back also contracts the streams into the hidden
    # states the layer stack hands on.
    is_last_layer: bool = False
    h_res: Optional[torch.Tensor] = None
    h_post: Optional[torch.Tensor] = None
    # Optional terminal write-back that returns the contracted rows directly.
    hc_post_contract: Optional[Callable] = None
    # The initial attention read may expand the embedding inside its kernel.
    initial_hidden_size: int = 0

    @staticmethod
    def _resolve_out_norm(out_norm):
        if out_norm is None:
            return None, None
        return out_norm.weight.data, out_norm.variance_epsilon

    def read_attn_input(
        self, hidden_states, out_norm: Optional[torch.nn.Module] = None
    ):
        residual = hidden_states
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        hidden_states, self.h_res, self.h_post, norm_fused = self.hc_attn_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def update_and_read_ffn_input(
        self, hidden_states, residual, out_norm: Optional[torch.nn.Module] = None
    ):
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        if self.mix_mhc_post_ihc_pre is not None and hidden_states.shape[0] != 0:
            # NPU fused mHC-post + iHC-pre + FFN-norm (attn=mHC, ffn=iHC). Norm is
            # applied inside the kernel, so out_norm must not run again. Returns
            # None when the kernel declines (platform/shape), then the chain runs.
            fused = self.mix_mhc_post_ihc_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_res=self.h_res,
                h_post=self.h_post,
                out_norm_weight=out_norm_weight,
                out_norm_eps=out_norm_eps,
            )
            if fused is not None:
                hidden_states, residual, self.h_post = fused
                self.h_res = None
                return hidden_states, residual
        if self.hc_ffn_post_pre is not None and hidden_states.shape[0] != 0:
            # Returns None when it declines -- no fused kernel for this platform
            # or shape, or a shape the fusion is slower at -- and the chain runs.
            fused = self.hc_ffn_post_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_res=self.h_res,
                h_post=self.h_post,
                out_norm_weight=out_norm_weight,
                out_norm_eps=out_norm_eps,
            )
            if fused is not None:
                hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
                if out_norm is not None and not norm_fused:
                    hidden_states = out_norm(hidden_states)
                return hidden_states, residual

        hidden_states = self.hc_post(hidden_states, residual, self.h_res, self.h_post)
        residual = hidden_states
        hidden_states, self.h_res, self.h_post, norm_fused = self.hc_ffn_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def apply_post(self, hidden_states, residual):
        return self.hc_post(hidden_states, residual, self.h_res, self.h_post)

    def clear_coefficients(self):
        self.h_res = None
        self.h_post = None

    def slice_residual_attn_tp(self, residual):
        parallel = get_parallel()
        rank, size = parallel.attn_tp_rank, parallel.attn_tp_size
        self.h_res = self.h_res.tensor_split(size)[rank]
        self.h_post = self.h_post.tensor_split(size)[rank]
        return residual.tensor_split(size)[rank]

    def gather_residual_attn_tp(self, residual):
        raise NotImplementedError(
            "Unsupported: h_res/h_post allgather not implemented."
        )

    def residual_ops(self) -> LayerResidualOps:
        return LayerResidualOps(
            attn_readout=_AttnReadout(self),
            attn_update=_AttnUpdate(self),
            ffn_readout=_FfnReadout(self),
            ffn_update=_FfnUpdate(self),
        )

    @staticmethod
    def facts(*, defer_ffn_post: bool = False) -> LayerResidualOps:
        """What residual_ops() declares (see facts_of): the class constants
        of its reads and updates, the same for every layer whatever
        parameters it holds, so the stages of a layer that is not built
        declare them too."""
        ffn_update = UpdateFacts.of(_FfnUpdate)
        if defer_ffn_post:
            ffn_update = UpdateFacts(
                is_plain_add=ffn_update.is_plain_add,
                applied_at_exit=False,
                outlives_layer=True,
                writes_stream=ffn_update.writes_stream,
                quantized_sum=ffn_update.quantized_sum,
            )
        return LayerResidualOps(
            attn_readout=ReadFacts.of(_AttnReadout),
            attn_update=UpdateFacts.of(_AttnUpdate),
            ffn_readout=ReadFacts.of(_FfnReadout),
            ffn_update=ffn_update,
        )


class _AttnReadout:
    """hc_pre and the input norm, from streams that already hold the previous
    layer's output: an MHC layer takes its input written back. A
    ``post_residual_addition`` is not applied."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state

    def init_residual(self, hidden_states):
        if self.state.initial_hidden_size:
            return hidden_states
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if quant_format:
            raise NotImplementedError(f"an MHC attention input in {quant_format=}")
        state = self.state
        if state.initial_hidden_size and residual.shape[-1] == state.initial_hidden_size:
            fused = state.hc_attn_post_pre(
                hidden_states=residual, residual=None, h_post=None, out_norm=norm
            )
            if fused is not None:
                layer_input, expanded, state.h_res, state.h_post = fused
                return layer_input, expanded
            residual = hc_expand(residual, state.hc_mult)
        return state.read_attn_input(residual, out_norm=norm)

    def update_and_read(self, update, hidden_states, residual, norm, **kwargs):
        # The previous FFN deferred its write-back so this read can fuse it
        # with the full mHC pre and the input norm. Declining (or an update
        # that is not a deferred FFN) runs the two steps in sequence.
        if (
            self.state.hc_attn_post_pre is not None
            and isinstance(update, _FfnUpdate)
            and update.state.h_res is None  # the fused post assumes an identity residual
            and update.state.h_post is not None
            and hidden_states.shape[0] != 0
            and not kwargs.get("quant_format")
            and kwargs.get("post_residual_addition") is None
        ):
            fused = self.state.hc_attn_post_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_post=update.state.h_post,
                out_norm=norm,
            )
            if fused is not None:
                layer_input, new_residual, h_res, h_post = fused
                update.state.clear_coefficients()
                self.state.h_res = h_res
                self.state.h_post = h_post
                return layer_input, new_residual
        hidden_states = update.update(hidden_states, residual)
        return self.state.read_attn_input(hidden_states, out_norm=norm)


class _AttnUpdate:
    """hc_post with the coefficients the attention's read produced. It is not a
    plain add, so it runs only once the sum it writes in is complete."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = False
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state

    def update(self, hidden_states, residual):
        return self.state.apply_post(hidden_states, residual)

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)


class _FfnReadout:
    """The attention output's hc_post and the FFN input's hc_pre and norm, fused
    in hc_ffn_post_pre when it takes the batch."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state

    def init_residual(self, hidden_states):
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        raise NotImplementedError("an MHC FFN input read without its attention")

    def update_and_read(self, update, hidden_states, residual, norm, **kwargs):
        if not isinstance(update, _AttnUpdate) or update.state is not self.state:
            raise NotImplementedError(f"an MHC FFN input after {update=}")
        return self.state.update_and_read_ffn_input(
            hidden_states, residual, out_norm=norm
        )


class _FfnUpdate:
    """hc_post with the coefficients the FFN input's read produced, which this
    layer runs itself; the last layer also contracts the streams into the
    hidden states the layer stack hands on."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = True
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state
        # A deferred write-back is consumed by the next layer's attention read,
        # which fuses it with the mHC pre and norm. It must outlive this layer
        # so the stream can carry it. The last layer must write the stream at
        # its exit because it also contracts it.
        self.applied_at_exit = not state.defer_ffn_post
        self.outlives_layer = state.defer_ffn_post

    def update(self, hidden_states, residual):
        if self.state.is_last_layer and self.state.hc_post_contract is not None:
            out = self.state.hc_post_contract(
                hidden_states, residual, self.state.h_res, self.state.h_post
            )
            if out is not None:
                self.state.clear_coefficients()
                return out
        hidden_states = self.state.apply_post(hidden_states, residual)
        self.state.clear_coefficients()
        if self.state.is_last_layer:
            hidden_states = hc_contract(hidden_states, self.state.hc_mult)
        return hidden_states

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)
