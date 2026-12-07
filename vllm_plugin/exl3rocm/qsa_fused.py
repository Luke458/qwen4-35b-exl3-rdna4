"""EXL3_FUSED_QK_NORM=1 (default; 0 = vLLM's path): Qwen4 full-attention layers use vLLM's fused q/k RMSNorm + RoPE + gate kernel.

Qwen3NextAttention (which Qwen4ExpQSAAttention extends) collapses split -> q/k GemmaRMSNorm -> partial NeoX RoPE ->
gate copy into one Triton launch (`fused_qk_rmsnorm_rope_gate`); Qwen4ExpQSAAttention enables it for text-only
models with a NeoX rotary and an output gate, but only on CUDA (`use_fused_qk_norm_rope_gate`), so on ROCm the eager
sequence runs, ~20 small kernels per layer. The kernel is plain Triton: this drops the CUDA condition. EXL3_CHECK_QK_FUSED=1 runs both paths for the
first calls of each layer and logs the largest difference (debug, eager only).
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_FUSED_QK_NORM"
_CHECK = {"left": int(os.environ.get("EXL3_CHECK_QK_FUSED_CALLS", "4")) if os.environ.get("EXL3_CHECK_QK_FUSED") == "1"
          else 0}


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import qsa
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: Qwen4 QSA not importable (%s)", ENV, e)
        return
    cls = qsa.Qwen4ExpQSAAttention
    if getattr(cls, "_exl3_fused_qk", False):
        return
    orig_init = cls.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        # Qwen4ExpQSAAttention's own condition (qsa.py) minus `current_platform.is_cuda()`
        mm = getattr(getattr(kw.get("vllm_config"), "model_config", None), "multimodal_config", None)
        text_only = mm is None or mm.language_model_only
        if self.attn_output_gate and getattr(self.rotary_emb, "is_neox_style", False) and text_only \
                and not self.use_fused_qk_norm_rope_gate:
            self.use_fused_qk_norm_rope_gate = True
            if not _CHECK.get("logged"):
                _CHECK["logged"] = True
                logger.info("exl3rocm: %s=1: Qwen4 attention uses the fused q/k norm + RoPE + gate kernel", ENV)

    cls.__init__ = __init__

    if _CHECK["left"]:
        orig_proj = cls._project_qkv_gate

        def _project_qkv_gate(self, qkv, positions):
            out = orig_proj(self, qkv, positions)
            if _CHECK["left"] > 0 and self.use_fused_qk_norm_rope_gate \
                    and not torch.cuda.is_current_stream_capturing():
                _CHECK["left"] -= 1
                self.use_fused_qk_norm_rope_gate = False
                try:
                    ref = orig_proj(self, qkv, positions)
                finally:
                    self.use_fused_qk_norm_rope_gate = True
                diffs = [float((a.float() - b.float()).abs().max()) for a, b in zip(out, ref) if a is not None]
                scale = [float(b.float().abs().max()) for b in ref if b is not None]
                logger.warning("exl3rocm: QK_FUSED_CHECK tokens=%d max|diff| q %.3e k %.3e v %.3e gate %.3e "
                               "(max|ref| %s)", qkv.shape[0], *diffs, ", ".join(f"{s:.2f}" for s in scale))
            return out

        cls._project_qkv_gate = _project_qkv_gate
    cls._exl3_fused_qk = True
