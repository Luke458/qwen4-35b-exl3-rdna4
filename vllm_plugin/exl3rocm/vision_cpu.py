"""
EXL3_VISION_CPU=1: run the Qwen3-VL vision tower (`Qwen3_VisionTransformer`, the `.visual` of the Qwen3.5 /
Qwen4 ConditionalGeneration models) on the CPU, so its weights (0.83 GiB on Qwen4-35B-A3B) and its encoder
activations never use VRAM. Default off.

How:
- the tower is built under torch.device("cpu"), so the checkpoint loader copies its tensors straight into host
  memory (no transient VRAM); its linears get a plain F.linear method that never moves weights to the GPU;
- the tower is built in fp32 (EXL3_VISION_CPU_DTYPE: fp32 / bf16 / fp16), so the bf16 checkpoint loads straight
  into fp32: on AVX2 CPUs without bf16/fp16 GEMM, fp32 is ~6x faster than either 16-bit type;
- every vLLM CustomOp inside it runs forward_native; ViT attention runs torch SDPA per image (cu_seqlens);
  position embeddings use the eager interpolation (the default one is a Triton kernel);
- forward copies pixel_values to the host, runs the tower with EXL3_VISION_CPU_THREADS intra-op threads
  (default: physical cores), and returns the embeddings on the GPU in the language model's dtype.

Supports unquantized vision towers only (Qwen4-35B-A3B EXL3 keeps its vision tower in bf16). When the
checkpoint's vision linears are EXL3 (Qwen3.8-27B), the tower stays on the GPU with a warning.
"""
from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

ENV = "EXL3_VISION_CPU"
_DTYPES = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
           "fp16": torch.float16, "float16": torch.float16}


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def compute_dtype() -> torch.dtype:
    name = os.environ.get("EXL3_VISION_CPU_DTYPE", "fp32").lower()
    if name not in _DTYPES:
        raise ValueError(f"exl3rocm: EXL3_VISION_CPU_DTYPE={name!r}; use fp32, bf16 or fp16")
    return _DTYPES[name]


def num_threads() -> int:
    """EXL3_VISION_CPU_THREADS, else the physical cores this process may run on."""
    n = int(os.environ.get("EXL3_VISION_CPU_THREADS", "0") or 0)
    if n > 0:
        return n
    try:
        logical = len(os.sched_getaffinity(0))
    except AttributeError:
        logical = os.cpu_count() or 1
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        physical = logical
    return max(1, min(physical, logical))


def _rss_mib() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _quantized_vision(quant_config) -> bool:
    """True when the checkpoint stores vision linears in a format only the GPU kernels run (EXL3)."""
    mods = getattr(quant_config, "modules", None)
    return isinstance(mods, dict) and any(k.startswith("visual.") for k in mods)


def sdpa_varlen(query, key, value, cu_seqlens=None, scale=None):
    """Attention of each cu_seqlens segment on its own (no cross-image attention), as vLLM's TORCH_SDPA ViT
    path. query/key/value: (batch, seq, heads, head_dim); returns the same layout."""
    seq = query.shape[1]
    if cu_seqlens is None:
        lens = [seq]
    else:
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        lens = [n for n in lens if n > 0]  # padded cu_seqlens repeat the last offset
    outs = []
    for q, k, v in zip(query.split(lens, 1), key.split(lens, 1), value.split(lens, 1)):
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale)
        outs.append(o.transpose(1, 2))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def _attn_forward(attn):
    """forward for one MMEncoderAttention on host tensors (its CUDA dispatch would pick FA / Triton)."""
    def forward(query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None):
        bsz, q_len = query.shape[:2]
        kv_len = key.shape[1]
        is_reshaped = query.dim() != 4
        q, k, v = attn.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        if attn.num_kv_heads != attn.num_heads:
            rep = attn.num_heads // attn.num_kv_heads
            k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
        out = sdpa_varlen(q, k, v, cu_seqlens, attn.scale)
        return out.reshape(bsz, q_len, -1) if is_reshaped else out
    return forward


def _make_cpu_linear_method():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class CpuLinearMethod(UnquantizedLinearMethod):
        """Dense weights kept on the host; nothing to process, nothing to move to the GPU."""
        requires_device_loading = False

        def process_weights_after_loading(self, layer):
            pass

        def apply(self, layer, x, bias=None):
            return F.linear(x, layer.weight, bias)

    return CpuLinearMethod


def _pos_embed_native(tower, grid_thw):
    from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native
    return torch.cat([pos_embed_interpolate_native(tower.pos_embed.weight, t, h, w, tower.num_grid_per_side,
                                                   tower.spatial_merge_size, tower.dtype)
                      for t, h, w in grid_thw], dim=0)


def to_cpu_tower(tower, out_device, out_dtype):
    """Turn a freshly built (not yet loaded) Qwen3_VisionTransformer into the host variant."""
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    cpu_linear = _make_cpu_linear_method()
    tower.to("cpu")  # stragglers built outside our device scope (the caller-built input_norm)
    tower.attn_backend = AttentionBackendEnum.TORCH_SDPA
    n_lin = n_ops = 0
    for m in tower.modules():
        if isinstance(m, LinearBase):
            m.quant_method = cpu_linear()
            n_lin += 1
        if isinstance(m, MMEncoderAttention):
            m.attn_backend = AttentionBackendEnum.TORCH_SDPA
            m.is_flash_attn_backend = False
            if getattr(m, "fp8_enabled", False):
                raise NotImplementedError("exl3rocm: EXL3_VISION_CPU does not support fp8 ViT attention")
            m._forward_method = _attn_forward(m)
            n_ops += 1
        elif isinstance(m, CustomOp):
            m._forward_method = m.forward_native
            n_ops += 1
    tower.fast_pos_embed_interpolate = lambda grid_thw: _pos_embed_native(tower, grid_thw)
    tower._exl3_cpu = True
    tower._exl3_cpu_ready = False
    tower._exl3_out_device = out_device
    tower._exl3_out_dtype = out_dtype
    # finalize_model_weights runs this after every load (children first): cast once the weights are in
    tower.process_weights_after_loading = lambda: finalize_cpu_tower(tower)
    logger.info("exl3rocm: vision tower on the CPU (%s): %d linears, %d custom ops on their native path, "
                "%d threads, embeddings returned to %s as %s", ENV, n_lin, n_ops, num_threads(), out_device,
                out_dtype)


def finalize_cpu_tower(tower):
    if getattr(tower, "_exl3_cpu_ready", False):
        return
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase
    dt = compute_dtype()
    if any(p.dtype != dt for p in tower.parameters()):  # built in another dtype (not through install())
        tower.to(dt)
        for m in tower.modules():
            if isinstance(m, RotaryEmbeddingBase):  # the build-time cache was rounded to the build dtype
                m.cos_sin_cache = m._compute_cos_sin_cache().to(dt)
    bad = [n for n, p in list(tower.named_parameters()) + list(tower.named_buffers()) if p.device.type != "cpu"]
    assert not bad, f"exl3rocm: CPU vision tower has device tensors: {bad[:5]}"
    nbytes = sum(p.numel() * p.element_size() for p in tower.parameters())
    tower._exl3_cpu_ready = True
    logger.info("exl3rocm: CPU vision tower ready: %.2f GiB of %s weights in host memory (process RSS %d MiB)",
                nbytes / 2**30, dt, _rss_mib())


def cpu_forward(orig_forward, tower, x, grid_thw):
    if not tower._exl3_cpu_ready:
        finalize_cpu_tower(tower)
    t0 = time.perf_counter()
    grid = grid_thw.tolist() if isinstance(grid_thw, torch.Tensor) else [list(g) for g in grid_thw]
    x_cpu = x.to("cpu")  # synchronous: the tower's own .to(non_blocking=True) would race a D2H copy
    prev = torch.get_num_threads()
    n = num_threads()
    if n != prev:
        torch.set_num_threads(n)
    try:
        y = orig_forward(tower, x_cpu, grid)
    finally:
        if n != prev:
            torch.set_num_threads(prev)
    out = y.to(tower._exl3_out_device, tower._exl3_out_dtype)
    if os.environ.get("EXL3_VISION_CPU_LOG", "1") != "0":
        logger.info("exl3rocm: CPU vision tower: %d patches (grids %s) -> %d tokens in %.2f s (%d threads, "
                    "RSS %d MiB)", x.shape[0], grid, out.shape[0], time.perf_counter() - t0, n, _rss_mib())
    return out


def install():
    """Patch Qwen3_VisionTransformer (no-op unless EXL3_VISION_CPU=1)."""
    if not enabled():
        return
    try:
        from vllm.model_executor.models import qwen3_vl
    except Exception as e:  # pragma: no cover
        logger.warning("exl3rocm: %s=1 but qwen3_vl is not importable (%s); vision stays on the GPU", ENV, e)
        return
    cls = qwen3_vl.Qwen3_VisionTransformer
    if getattr(cls, "_exl3_vision_cpu", False):
        return
    orig_init, orig_forward = cls.__init__, cls.forward

    def __init__(self, *args, **kwargs):
        qc = kwargs.get("quant_config", args[2] if len(args) > 2 else None)
        if _quantized_vision(qc):
            logger.warning("exl3rocm: %s=1, but this checkpoint's vision linears are EXL3 (GPU kernels only); "
                           "the vision tower stays on the GPU", ENV)
            return orig_init(self, *args, **kwargs)
        out_device = torch.empty(0).device  # the loader's target device (its torch.device context)
        if out_device.type == "cpu" and torch.cuda.is_available():
            out_device = torch.device("cuda", torch.cuda.current_device())
        out_dtype = torch.get_default_dtype()  # the model dtype (set_default_torch_dtype during init)
        # build in the compute dtype: the loader copies the bf16 checkpoint straight into fp32 host tensors
        # (no second, 16-bit copy of the tower in host memory, no cast after loading)
        from vllm.utils.torch_utils import set_default_torch_dtype
        with torch.device("cpu"), set_default_torch_dtype(compute_dtype()):
            orig_init(self, *args, **kwargs)
        to_cpu_tower(self, out_device, out_dtype)

    def forward(self, x, grid_thw, *, encoder_metadata=None):
        if getattr(self, "_exl3_cpu", False):
            return cpu_forward(orig_forward, self, x, grid_thw)
        return orig_forward(self, x, grid_thw, encoder_metadata=encoder_metadata)

    cls.__init__ = __init__
    cls.forward = forward
    cls._exl3_vision_cpu = True
    logger.info("exl3rocm: %s=1: Qwen3-VL vision towers will run on the CPU", ENV)
