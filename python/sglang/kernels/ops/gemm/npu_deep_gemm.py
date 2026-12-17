"""DeepGEMM-Ascend dense BF16 projection helpers."""

import torch


def can_use_npu_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Check the NT layout and dimensions used by the Ascend BF16 kernel."""
    return (
        x.device.type == weight.device.type == "npu"
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and x.shape[1] == weight.shape[1]
        and weight.is_contiguous()
        and weight.shape[1] % 64 == 0
        and weight.shape[0] % 16 == 0
    )


def npu_bf16_gemm(x, weight, gemm, *, out=None, output_dtype=torch.bfloat16):
    """Run BF16 NT GEMM with FP32 output as in the Ascend DeepGEMM API.

    Cast back for projections whose original matmul returned BF16. A caller-owned
    buffer is used only when its dtype and layout match the requested output.
    """
    shape = (x.shape[0], weight.shape[0])
    if out is not None and (
        out.shape != shape
        or out.dtype != output_dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        out = None
    fp32_out = out if output_dtype == torch.float32 else None
    if fp32_out is None:
        fp32_out = x.new_empty(shape, dtype=torch.float32)
    if x.shape[0]:
        gemm(x.contiguous(), weight, fp32_out)
    if output_dtype == torch.float32:
        return fp32_out
    if out is not None:
        out.copy_(fp32_out)
        return out
    return fp32_out.to(output_dtype)


# Keep the LM head entry points for existing callers.
can_use_npu_bf16_lm_head = can_use_npu_bf16_gemm
npu_bf16_lm_head = npu_bf16_gemm
