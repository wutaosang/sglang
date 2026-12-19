from typing import Optional

import torch
import torch.nn.functional as F

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_fn = None


def _to_seq_first(tensor: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "BNSD":
        return tensor.transpose(1, 2)
    if layout == "NTD":
        return tensor.transpose(0, 1)
    return tensor


@register_impl(
    "attention.kda.chunk_kda_fwd", "cce", supported_generations={Generation.ARCH35}
)
def _cce_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
):
    def check(condition: bool, message: str):
        if not condition:
            raise RuntimeError("chunk_kda_fwd: " + message)

    check(chunk_size == 64, "chunkSize must be 64 for cce")
    check(
        layout in ("BSND", "BNSD", "TND", "NTD"),
        "layout must be BSND, BNSD, TND or NTD",
    )
    check(
        all(x.dtype == torch.bfloat16 for x in (q, k, v)),
        "q, k and v must be bfloat16",
    )
    check(g.dtype in (torch.float32, torch.bfloat16), "g must be float32 or bfloat16")
    check(
        beta.dtype in (torch.float32, torch.bfloat16),
        "beta must be float32 or bfloat16",
    )
    for name, value in (
        ("a_log", a_log),
        ("dt_bias", dt_bias),
        ("initial_state", initial_state),
    ):
        if value is not None:
            check(value.dtype == torch.float32, name + " must be float32")
    if use_gate_in_kernel:
        check(a_log is not None, "a_log is required when use_gate_in_kernel is true")
        if safe_gate:
            check(
                -5.0 <= lower_bound < 0.0,
                "lower_bound must be in [-5, 0) when safe_gate is true",
            )
    check(
        not any(
            (
                output_gk,
                output_w,
                output_u,
                output_qg,
                output_kg,
                output_v_new,
            )
        ),
        "cce backend does not materialize intermediate training outputs",
    )

    rank3 = layout in ("TND", "NTD")
    rank = 3 if rank3 else 4
    check(
        all(x.ndim == rank for x in (q, k, v, g)) and beta.ndim == rank - 1,
        "q/k/v/g and beta ranks must match layout: rank3/rank2 for TND/NTD, rank4/rank3 for BSND/BNSD.",
    )
    if rank3:
        heads, tokens = q.shape[:2] if layout == "NTD" else (q.shape[1], q.shape[0])
        values = v.shape[0] if layout == "NTD" else v.shape[1]
        batch = 1
    else:
        batch = q.shape[0]
        tokens, heads = q.shape[1:3] if layout == "BSND" else (q.shape[2], q.shape[1])
        values = v.shape[2] if layout == "BSND" else v.shape[1]
    kd, vd = q.shape[-1], v.shape[-1]
    check(q.shape == k.shape, "q and k must have identical shape")
    check(kd == 128 and vd == 128, "cce backend requires K == 128 and V == 128")
    check(
        heads > 0 and values >= heads and values % heads == 0,
        "H and HV must be positive, HV must be a multiple of H",
    )
    check(tokens > 0, "invalid sequence length")

    sequences = batch
    cu_c = None
    if cu_seqlens is not None:
        check(batch == 1, "cu_seqlens requires B == 1 for cce")
        check(
            cu_seqlens.dtype in (torch.int64, torch.int32),
            "cu_seqlens must be int64 or int32",
        )
        check(
            cu_seqlens.ndim == 1 and cu_seqlens.numel() >= 2,
            "cu_seqlens must contain at least [0, T]",
        )
        sequences = cu_seqlens.numel() - 1
        cu_c = cu_seqlens.contiguous()
    if chunk_indices is not None:
        check(cu_seqlens is not None, "chunk_indices requires cu_seqlens")
        check(chunk_indices.dtype == torch.int64, "chunk_indices must be int64")
        check(
            (chunk_indices.ndim == 2 and chunk_indices.shape[1] == 2)
            or (chunk_indices.ndim == 1 and chunk_indices.numel() % 2 == 0),
            "chunk_indices must have shape [total_chunks, 2] or flat [2 * total_chunks]",
        )
        check(
            (chunk_indices.numel() // 2) >= ((tokens + 63) // 64),
            "chunk_indices has fewer chunks than ceil(T / 64)",
        )

    if initial_state is not None:
        check(
            tuple(initial_state.shape) == (sequences, values, 128, 128),
            "initial_state must be [N,HV,128,128]",
        )

    q_seq = _to_seq_first(q, layout)
    k_seq = _to_seq_first(k, layout)
    v_seq = _to_seq_first(v, layout)
    g_seq = _to_seq_first(g, layout)
    beta_seq = _to_seq_first(beta, layout)

    if values != heads:
        head_axis = 1 if rank3 else 2
        repeat = values // heads
        q_seq = q_seq.repeat_interleave(repeat, dim=head_axis)
        k_seq = k_seq.repeat_interleave(repeat, dim=head_axis)

    q_c = q_seq.contiguous()
    k_c = k_seq.contiguous()
    v_c = v_seq.contiguous()
    beta_c = beta_seq.to(torch.bfloat16).contiguous()

    if not use_gate_in_kernel:
        g_c = g_seq.to(torch.bfloat16).contiguous()
        gate_preactivated = True
        a_log_c = None
        dt_bias_c = None
    elif safe_gate:
        g_c = g_seq.to(torch.bfloat16).contiguous()
        gate_preactivated = False
        a_log_c = a_log.reshape(-1).contiguous()
        dt_bias_c = (
            dt_bias.reshape(-1).contiguous()
            if dt_bias is not None
            else torch.zeros((values, 128), dtype=torch.float32, device=q.device)
        )
    else:
        g_f32 = g_seq.float()
        if dt_bias is not None:
            bias_shape = (1, values, 128) if rank3 else (1, 1, values, 128)
            g_f32 = g_f32 + dt_bias.reshape(bias_shape)
        decay_shape = (1, values, 1) if rank3 else (1, 1, values, 1)
        g_c = (
            (-a_log.float().reshape(decay_shape).exp() * F.softplus(g_f32))
            .to(torch.bfloat16)
            .contiguous()
        )
        gate_preactivated = True
        a_log_c = None
        dt_bias_c = None

    init_c = None
    if initial_state is not None:
        init_c = (
            initial_state.contiguous()
            if state_v_first
            else initial_state.transpose(-1, -2).contiguous()
        )

    h_buf = None
    seq_chunk_offsets = None
    if output_h:
        if cu_c is not None:
            if chunk_indices is not None:
                num_chunks = chunk_indices.numel() // 2
            else:
                if (
                    hasattr(torch, "npu")
                    and hasattr(torch.npu, "is_current_stream_capturing")
                    and torch.npu.is_current_stream_capturing()
                ):
                    raise RuntimeError(
                        "chunk_kda_fwd: varlen output_h=True inside NPUGraph capture "
                        "requires precomputed chunk_indices to avoid D2H sync"
                    )
                seqlens = cu_c[1:] - cu_c[:-1]
                chunks_per_seq = torch.div(seqlens + 63, 64, rounding_mode="floor")
                seq_chunk_offsets = torch.empty(
                    (sequences,), dtype=torch.int64, device=q.device
                )
                seq_chunk_offsets[0] = 0
                if sequences > 1:
                    torch.cumsum(chunks_per_seq[:-1], dim=0, out=seq_chunk_offsets[1:])
                num_chunks = int(chunks_per_seq.sum().item())
        else:
            num_chunks = (tokens + 63) // 64
        h_shape = (
            (num_chunks, values, 128, 128)
            if rank3
            else (batch, num_chunks, values, 128, 128)
        )
        h_buf = torch.empty(h_shape, dtype=torch.bfloat16, device=q.device)

    attn_out, final_state = torch.ops.cce.flash_kda_fwd(
        q_c,
        k_c,
        v_c,
        g_c,
        beta_c,
        a_log_c,
        dt_bias_c,
        float(scale),
        float(lower_bound),
        init_c,
        cu_c,
        None,
        None,
        False,
        output_final_state,
        torch.float32,
        0,
        True,
        gate_preactivated,
        True,
        h_buf,
        None,
        None,
        seq_chunk_offsets,
    )
    if final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2).contiguous()
    if h_buf is not None and not state_v_first:
        h_buf = h_buf.transpose(-1, -2).contiguous()
    return (
        attn_out,
        final_state,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        h_buf,
    )


@register_impl("attention.kda.chunk_kda_fwd", "auto")
@register_impl("attention.kda.chunk_kda_fwd", "ascendc")
def _ascendc_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
):
    return torch.ops.npu.chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
    )


@register_impl("attention.kda.chunk_kda_fwd", "torch_native")
def _torch_native_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.kda.chunk_kda_fwd import (
            chunk_kda_fwd,
        )

        _torch_native_fn = chunk_kda_fwd
    return _torch_native_fn(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
    )


@register_operator("attention.kda.chunk_kda_fwd")
def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
    impl="auto",
):
    """Run fused per-channel KDA prefill; auto selects AscendC.

    Args:
        q: (B, S, H, K) bfloat16 (layout-dependent, see ``layout``).
        k: (B, S, H, K) bfloat16, same shape as q.
        v: (B, S, HV, V) bfloat16.
        g: (B, S, HV, K) float32 or bfloat16 log decay, or raw gate when activated internally.
        beta: (B, S, HV) float32 or bfloat16 delta coefficient.
        a_log: (HV,) float32 gate decay parameter, required when use_gate_in_kernel.
        dt_bias: (HV*K,) float32 gate bias.
        initial_state: (N, HV, K, V) [or (N, HV, V, K) when state_v_first] float32.
        cu_seqlens: (N+1,) int64 varlen sequence boundaries.
        chunk_indices: (2*NC,) int64 canonical (seq_id, chunk_id) pairs.
        layout: one of "BSND", "BNSD", "TND", "NTD".
        scale: query scaling factor, usually K^(-0.5).
        chunk_size: 64 or 128.
        safe_gate: whether to use a bounded gate.
        lower_bound: safe gate lower bound in [-5, 0).
        use_gate_in_kernel: whether to compute the activated gate in-kernel.
        state_v_first: whether the state tensors have (V, K) last two dims.
        output_final_state: return the FP32 final recurrent state; default True.
        output_gk: return chunk-local cumulative log2 decay; default False.
        output_w: return transformed keys; default False.
        output_u: return transformed values; default False.
        output_qg: return gated queries; default False.
        output_kg: return keys decayed to each chunk end; default False.
        output_v_new: return values corrected by the entering state; default False.
        output_h: return entering chunk states; default False.
        impl: "auto" (AscendC), "ascendc", "cce" (ARCH35, K=V=128, chunk_size=64), or "torch_native".

    Returns:
        A tuple of length 11:
        (attn_out, final_state?, gk?, aqk_out, akk_out, w?, u?, qg?, kg?, v_new?, h?).
        attn_out: (B, S, HV, V) [or (T, HV, V) for rank-3 layouts].
        final_state: (N, HV, K, V) [or (N, HV, V, K) when state_v_first] float32.
        gk: (B, HV, S, K) [or (HV, S, K)] float32.
        aqk_out/akk_out: (B, HV, S, C) [or (HV, S, C)].
        w/qg/kg: (B, HV, S, K) [or (HV, S, K)].
        u/v_new: (B, HV, S, V) [or (HV, S, V)].
        h: (B, NC, HV, K, V) [or (NC, HV, K, V)]; K/V swap when
            state_v_first=True. Unrequested optional outputs are None.

    Example:
        >>> from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd
        >>> q = torch.randn(1, 64, 1, 128, device="npu", dtype=torch.bfloat16)
        >>> k, v = torch.randn_like(q), torch.randn_like(q)
        >>> g = torch.full(q.shape, -0.01, device=q.device, dtype=torch.float32)
        >>> beta = torch.full(q.shape[:-1], 0.5, device=q.device, dtype=torch.float32)
        >>> outputs = chunk_kda_fwd(q, k, v, g, beta, scale=128**-0.5)
        >>> outputs[0].shape
        torch.Size([1, 64, 1, 128])
    """
    return get_impl_by_name("attention.kda.chunk_kda_fwd", impl)(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
    )
