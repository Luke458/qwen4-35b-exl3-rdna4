"""EXL3_GEMMA_NORM=1 (default; 0 = vLLM's path): GemmaRMSNorm (no residual) as one Triton kernel on ROCm.

vLLM's GemmaRMSNorm.forward_cuda is forward_native: `weight.float() + 1.0`, then the IR rms_norm op with that fp32
weight. vLLM's C++ RMSNorm only takes a weight of the input's dtype, so the IR op falls back to its PyTorch
implementation: ~10 small kernels per call (cast, add, cast, pow, mean, add, rsqrt, mul, mul, cast). Qwen4 calls
it ~40 times per decoded token (the full-attention layers' q/k norms and their indexer's). This computes the same
thing in one kernel: y = fp32(x) * rsqrt(mean(fp32(x)^2) + eps) * (1 + fp32(w)), cast to x's dtype.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_GEMMA_NORM"
_k = None
_logged = []


def _kernel():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit
        def gemma_rms_norm(x_ptr, w_ptr, y_ptr, D, stride_x, stride_y, EPS, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            offs = tl.arange(0, BLOCK)
            m = offs < D
            x = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
            var = tl.sum(x * x, 0) / D
            w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32) + 1.0
            y = x * tl.rsqrt(var + EPS) * w
            tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=m)

        _k = gemma_rms_norm
    return _k


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    shape = x.shape
    D = shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty((x2.shape[0], D), dtype=x.dtype, device=x.device)
    if x2.shape[0]:
        _kernel()[(x2.shape[0],)](x2, weight, y, D, x2.stride(0), y.stride(0), eps,
                                  BLOCK=1 << (D - 1).bit_length())
    return y.view(shape)


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    from vllm.platforms import current_platform
    if not current_platform.is_rocm():
        return
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    if getattr(GemmaRMSNorm, "_exl3_gemma_norm", False):
        return
    orig = GemmaRMSNorm.forward_cuda

    def forward_cuda(self, x, residual=None):
        if residual is None and x.dtype in (torch.float16, torch.bfloat16) and x.shape[-1] <= 16384 \
                and self.weight.shape[-1] == x.shape[-1] and x.is_cuda:
            if not _logged:
                _logged.append(1)
                logger.info("exl3rocm: %s=1: GemmaRMSNorm without residual runs as one Triton kernel", ENV)
            return gemma_rms_norm(x, self.weight, self.variance_epsilon)
        return orig(self, x, residual)

    GemmaRMSNorm.forward_cuda = forward_cuda
    GemmaRMSNorm._exl3_gemma_norm = True
