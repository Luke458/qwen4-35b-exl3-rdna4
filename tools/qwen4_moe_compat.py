"""Runtime alias: serve Qwen4-35B-A3B (``Qwen4MoeForConditionalGeneration``) on the pinned fork.

The released Qwen4 MoE checkpoints use the same tensor layout and text-config keys as the fork's
``Qwen4ExpForConditionalGeneration`` (Qwen3.8-Flash-Next): gated-residual hyper-connections,
QSA-indexed full attention, GDN with a sigmoid output gate, a PLE n-gram layer and a hybrid MTP
head. Only the architecture string and the ``model_type`` names differ. This module registers the
new name against the existing implementation instead of patching the vendored source.

Call ``register()`` after the vendored ``exllamav3`` is importable and before loading a model.
"""

from __future__ import annotations

import torch

ARCH = "Qwen4MoeForConditionalGeneration"
_VISION_TYPES = {"qwen4_moe": "qwen4_exp", "qwen4_moe_vision": "qwen4_exp_vision"}


def register() -> None:
    from exllamav3.architecture import architectures, qwen3_5, qwen3_vl
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel

    registry = architectures.get_architectures()
    if ARCH in registry:
        return

    class Qwen4MoeConfig(Qwen4ExpConfig):
        arch_string = ARCH

        def __init__(self, directory: str, **kwargs):
            super().__init__(directory, **kwargs)
            _set_ngram_row_dim(self.ple_embed_dim // ((self.ngram_size - 1) * self.heads_per_ngram))

    # The config's model_classes still name Qwen4ExpModel (and its MTP / vision models)
    registry[ARCH] = {"architecture": ARCH, "config_class": Qwen4MoeConfig, "model_class": Qwen4ExpModel}

    # The vision tower reader checks model_type against an allowlist; map the new names onto
    # the qwen4_exp ones (the tower itself is the unchanged Qwen3.5 one).
    original = qwen3_vl.read_qwen3_vl_vision_config

    def read_vision_config(config_dict: dict):
        mapped = _VISION_TYPES.get(config_dict.get("model_type"))
        if mapped:
            config_dict = {**config_dict, "model_type": mapped}
        return original(config_dict)

    qwen3_5.read_qwen3_vl_vision_config = read_vision_config
    _accept_quantized_hc_weights()
    _fix_sigmoid_gate_proj()


def _fix_sigmoid_gate_proj() -> None:
    """Replace ext.add_sigmoid_gate_proj (z += x * sigmoid(y @ w)), wrong on AMD at every size.

    Its block reduction (reduction.cuh block_reduce_sum_broadcast_f) has every lane of warp 0
    store ``shared[0] = v``. NVIDIA happens to keep lane 0's full sum; RDNA keeps the last lane's
    partial, so the gate is garbage. BlockSparseMLP uses this kernel to merge the gated shared
    expert for every batch of <= 32 rows, i.e. every decode step and every short prefill chunk:
    the per-layer MoE output was 20-40% off. The kernel fix is ``if (lane_id == 0) shared[0] = v;``
    (verified standalone); until the extension is rebuilt with it, do the gate in torch.
    """
    from exllamav3.ext import exllamav3_ext as ext

    if getattr(ext, "_qwen4_sigmoid_gate_fixed", False):
        return

    def add_sigmoid_gate_proj(x, y, z, w):
        dim = x.shape[-1]
        gate = torch.sigmoid(y.reshape(-1, dim).float() @ w.float())  # (rows, 1)
        z.view(-1, dim).addcmul_(x.reshape(-1, dim), gate)

    ext.add_sigmoid_gate_proj = add_sigmoid_gate_proj
    ext._qwen4_sigmoid_gate_fixed = True


def _dequant_exl3(stc, key: str, device) -> torch.Tensor:
    """EXL3 tensor group at `key` -> dense fp16 weight in torch (out_features, in_features) layout."""
    from exllamav3.modules.quant.exl3 import LinearEXL3

    def opt(suffix, dev):
        k = key + suffix
        return stc.get_tensor(k, dev, optional=True, no_defer=True) if stc.has_tensor(k) else None

    trellis = stc.get_tensor(key + ".trellis", device, no_defer=True)
    k_in, k_out = trellis.shape[0] * 16, trellis.shape[1] * 16
    inner = LinearEXL3(None, k_in, k_out, None, opt(".su", device), opt(".sv", device), opt(".suh", device),
                       opt(".svh", device), trellis, opt(".mcg", "cpu"), opt(".mul1", "cpu"), None)
    w = inner.get_weight_tensor()           # (in, out)
    return w.T.contiguous()


def _accept_quantized_hc_weights() -> None:
    """The Mia-AiLab quant stores the per-site hyper-connection input_mix_weight_down/up as 8-bpw
    EXL3 groups; the fork's GatedResidual reads them as plain .weight tensors (its fused gr_mix
    kernels and prefill GEMMs consume dense fp16). Dequantize them once at load."""
    from exllamav3.modules.hyperconnections import GatedResidual
    from exllamav3.modules.module import Module

    if getattr(GatedResidual, "_qwen4_guard", False):
        return

    def load(self, device, **kwargs):
        stc = self.config.stc
        down_key = f"{self.key}.input_mix_weight_down"
        if stc.has_tensor(down_key + ".weight"):
            return original_load(self, device, **kwargs)
        Module.load(self, device, **kwargs)
        self.norm_w_raw = stc.get_tensor(f"{self.key}.hc_norm.weight", device, no_defer=True)
        down = _dequant_exl3(stc, down_key, device)
        up = _dequant_exl3(stc, f"{self.key}.input_mix_weight_up", device)
        inject = stc.get_tensor(f"{self.key}.block_inject_weight.weight", device,
                                no_defer=True) if self.use_combine else None
        self._prepare(down, up, inject)

    # Memory: _prepare keeps four dense fp16 copies of each site's matrices (proj_h = cat(down,
    # inject) and up_h for the prefill GEMMs, fn_h = proj_h * w and the repacked upx_h for the fused
    # decode kernel): ~1.3 GB over 80 sites, which does not fit next to this checkpoint on 16 GB.
    # Keep only fn_h / upx_h and run the prefill path from them.
    def prepare(self, down, up, inject):
        original_prepare(self, down, up, inject)
        self.proj_h = self.down_h = self.inject_h = self.up_h = None

    def mix(self, streams, cached=True):
        R = streams.shape[0] * streams.shape[1]
        if R <= self.FUSED_MAX_R:
            return original_mix(self, streams, cached)
        H, Dh = self.hc_mult, self.hidden_size
        s3 = streams.reshape(R, H, Dh)
        if s3.dtype != torch.float:
            s3 = s3.float()
        s3 = s3.contiguous()
        # unweighted per-stream RMSNorm; the norm weight is folded into fn_h's columns
        normed = torch.empty((R * H, Dh), dtype=torch.half, device=s3.device)
        ext.rms_norm(s3.view(R * H, Dh), None, normed, self.rms_eps, 0.0, 1.0, False, False)
        dm = torch.matmul(normed.view(R, H * Dh), self.fn_h.t())                  # (R, rank [+ H])
        t = F.silu(dm[:, : self.rank] / H)
        post = 2.0 * torch.sigmoid(dm[:, self.rank :].float() / H) if self.use_combine else None
        up = self.upx_h.permute(0, 1, 3, 2).reshape(H * Dh, self.rank)           # transient copy
        g = torch.matmul(t, up.t())                                               # (R, H * Dh)
        mixed = (torch.sigmoid(g.float()).view(R, H, Dh)
                 * (normed.float().view(R, H, Dh) * self.norm_w)).mean(dim=-2).half()
        return post, mixed

    import torch.nn.functional as F
    from exllamav3.ext import exllamav3_ext as ext

    original_load = GatedResidual.load
    original_prepare = GatedResidual._prepare
    original_mix = GatedResidual._mix
    GatedResidual.load = load
    GatedResidual._prepare = prepare
    GatedResidual._mix = mix
    GatedResidual._qwen4_guard = True


def _set_ngram_row_dim(row_dim: int) -> None:
    """Qwen4-35B-A3B's n-gram rows are 128-D (2048 / 16 heads); Flash-Next's were 160-D, which the
    fork hard-codes as ROW_DIM. The unquantized (bf16/fp16) table paths read the module-level
    constant at call time and are otherwise width-agnostic (the disk gather works in row bytes).
    The quantized table codec and its HIP dequant kernel are fixed at 160, so reject those."""
    from exllamav3.modules import ngram_embedding as ne
    from exllamav3.modules.quant.exl3_lib import ngram_codec

    ne.ROW_DIM = row_dim
    if row_dim == ngram_codec.ROW_DIM or getattr(ne.NGramEmbedding, "_qwen4_guard", False):
        return
    original_load = ne.NGramEmbedding.load

    def load(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        if self.mode is not None and self.mode.startswith("trellis") and ne.ROW_DIM != ngram_codec.ROW_DIM:
            raise NotImplementedError(
                f"quantized n-gram table with {ne.ROW_DIM}-D rows: the fork's codec only handles "
                f"{ngram_codec.ROW_DIM}-D rows")
        return result

    ne.NGramEmbedding.load = load
    ne.NGramEmbedding._qwen4_guard = True
