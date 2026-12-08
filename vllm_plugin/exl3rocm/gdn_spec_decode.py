"""EXL3_GDN_SPEC_FUSE=1 (default; 0 = vLLM's path): enable vLLM's ROCm Triton fused GDN MTP decode path for fp16.

vLLM main ships `fused_gdn_decode_post_conv_mtp_triton` (flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py)
which collapses the 8 extra PyTorch copy/cat/elementwise kernels + gated RMSNorm around the GDN speculative-decode
recurrent step into two Triton launches (-240 kernels / ~1.0 ms per MTP or DFlash2 step across Qwen4's 30 GDN layers).
The Triton kernels and their warmup are completely dtype-agnostic (internal fp32 math, storing in `out.dtype` and
`state.dtype`), but `QwenGatedDeltaNet._fused_gdn_decode_unsupported_reason` and `forward_cuda` still carry the CUDA
C++ kernel's bf16-only check, so fp16 EXL3 checkpoints fell back to the unfused path.

This module allows `torch.float16` on ROCm when all other fused-MTP requirements hold.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_GDN_SPEC_FUSE"


def _fp16_fused_gdn_supported(layer, vllm_config) -> bool:
    """Check every requirement of `fused_gdn_decode_post_conv_mtp_triton` for an fp16 ROCm model."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgdn
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or not qgdn.supports_fused_mtp_decode():
        return False
    conv_state_dtype, recurrent_state_dtype = layer.get_state_dtype()[:2]
    return (
        layer.beta_scale == 1.0
        and layer.A_log.dtype == torch.float32
        and not layer.gqa_interleaved_layout
        and layer.head_k_dim == 128
        and layer.head_v_dim == 128
        and layer.norm.activation in ("silu", "sigmoid")
        and getattr(layer.norm, "norm_before_gate", True)
        and getattr(layer.norm, "bias", None) is None
        and vllm_config.model_config.dtype in (torch.bfloat16, torch.float16)
        and conv_state_dtype in (torch.bfloat16, torch.float16)
        and recurrent_state_dtype in qgdn.FUSED_GDN_STATE_DTYPES
    )


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgdn
        from vllm.platforms import current_platform
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: QwenGatedDeltaNet not importable (%s)", ENV, e)
        return
    if not current_platform.is_rocm():
        return
    cls = qgdn.QwenGatedDeltaNetAttention
    if getattr(cls, "_exl3_gdn_spec_fuse", False):
        return

    orig_reason = cls._fused_gdn_decode_unsupported_reason
    orig_forward_cuda = cls.forward_cuda

    def _fused_gdn_decode_unsupported_reason(self, vllm_config):
        reason = orig_reason(self, vllm_config)
        if reason is not None and _fp16_fused_gdn_supported(self, vllm_config):
            logger.info_once(
                "exl3rocm: %s=1: enabling ROCm Triton fused GDN spec decode for fp16 (%s=0 to disable)",
                ENV, ENV,
            )
            return None
        return reason

    def forward_cuda(self, hidden_states, qkvz_input=None):
        if (
            self.enable_fused_gdn_spec_decode
            and hidden_states.dtype == torch.float16
            and self.norm.weight.dtype in (torch.float16, torch.float32)
            and not self.gqa_interleaved_layout
        ):
            num_tokens = hidden_states.size(0)
            qkvz_in = hidden_states if qkvz_input is None else qkvz_input
            if self._ba_stream is None:
                mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
                ba, _ = self.in_proj_ba(hidden_states)
            else:
                start, done = self._ba_events
                mixed_qkvz, (ba,) = qgdn.execute_in_parallel(
                    lambda: self.in_proj_qkvz(qkvz_in)[0],
                    [lambda: self.in_proj_ba(hidden_states)[0]],
                    start,
                    [done],
                    [self._ba_stream],
                    enable=num_tokens <= qgdn._BA_PROJ_OVERLAP_MAX_TOKENS
                    and torch.cuda.is_current_stream_capturing(),
                )
            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                mixed_qkvz,
                ba,
                core_attn_out,
                layer_name=qgdn._encode_layer_name(self.prefix),
            )
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            return output
        return orig_forward_cuda(self, hidden_states, qkvz_input=qkvz_input)

    cls._fused_gdn_decode_unsupported_reason = _fused_gdn_decode_unsupported_reason
    cls.forward_cuda = forward_cuda
    cls._exl3_gdn_spec_fuse = True
