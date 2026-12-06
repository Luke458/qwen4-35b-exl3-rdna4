"""Qwen4 MoE (Qwen4ExpForConditionalGeneration on vLLM main) helpers for EXL3 checkpoints.

vLLM builds the hyper-connection projections with quant_config=None (models/qwen4_exp/amd/
hyperconnection.py), and the merged ``input_mix_weight_down_block_inject`` mixes the checkpoint's
EXL3 ``input_mix_weight_down`` with a dense bf16 ``block_inject_weight`` plus padding rows, so those
groups cannot stay EXL3. ``dequant_hc_weights`` turns them into dense ``<base>.weight`` tensors in the
checkpoint stream, before vLLM's name mapping, so the model's own stacked-param rules apply unchanged.
Cost: ~0.65 GiB of fp16 instead of ~0.33 GiB EXL3 (measured layout, experiments/0030-vllm-main).
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Iterator

import torch

HAD_DIM = 128  # exllamav3 had_k = had_n = 128 (plain Sylvester order)
_HC = re.compile(r"^(.*hyper_connection\.input_mix_weight_(?:down|up))\.(trellis|suh|svh|mcg|mul1)$")
_had_cache: dict[tuple, torch.Tensor] = {}


def _hadamard(device, dtype=torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    if key not in _had_cache:
        h = torch.ones(1, 1, dtype=dtype)
        while h.shape[0] < HAD_DIM:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _had_cache[key] = (h / math.sqrt(HAD_DIM)).to(device)
    return _had_cache[key]


def exl3_dequant(group: dict[str, torch.Tensor], device="cuda", out_dtype=torch.float16) -> torch.Tensor:
    """EXL3 tensor group (trellis [in/16, out/16, 16K] int16, suh [in], svh [out], mcg|mul1) ->
    dense weight in torch (out_features, in_features) layout. Mirrors LinearEXL3.get_weight_tensor."""
    import exllamav3_ext as ext

    trellis = group["trellis"].to(device)
    k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
    K = trellis.shape[2] // 16
    w = torch.empty((k, n), dtype=torch.half, device=device)
    ext.reconstruct(w, trellis, K, "mcg" in group, "mul1" in group)
    had = _hadamard(device)
    w = (had @ w.float().view(-1, HAD_DIM, n)).view(k, n)
    w *= group["suh"].to(device).float().unsqueeze(1)
    w = (w.view(k, -1, HAD_DIM) @ had).view(k, n)
    w *= group["svh"].to(device).float().unsqueeze(0)
    return w.t().contiguous().to(out_dtype)


def dequant_hc_weights(weights: Iterable[tuple[str, torch.Tensor]], device="cuda",
                       out_dtype=torch.float16) -> Iterator[tuple[str, torch.Tensor]]:
    """weights_transform: replace EXL3 hyper-connection groups by dense ``<base>.weight``.

    Idempotent (dense names pass through), so it is safe when nested AutoWeightsLoaders apply the
    quant config's mapper more than once. Buffers partial groups across checkpoint files.
    ``hyper_connection_mixer.*`` is dense in the checkpoint and does not match the pattern."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        m = _HC.match(name)
        if m is None:
            yield name, tensor
            continue
        base, part = m.groups()
        group = pending.setdefault(base, {})
        group[part] = tensor
        if {"trellis", "suh", "svh"} <= group.keys() and ({"mcg", "mul1"} & group.keys()):
            del pending[base]
            yield f"{base}.weight", exl3_dequant(group, device, out_dtype)
    if pending:
        raise RuntimeError(f"incomplete EXL3 hyper-connection groups: {sorted(pending)}")
