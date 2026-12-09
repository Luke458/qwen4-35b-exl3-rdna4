"""Smaller exact-window tables for Qwen4 QSA with vLLM's Octave KV cache (``--kv-cache-dtype octave_*``).

With an Octave cache, every QSA attention layer (``vllm/models/qwen4_exp/amd/qsa.py``,
``Qwen4ExpQSAImpl``) keeps two fp16 shadow tables so sparse decode can read the 64 most recent
tokens and the first 4 tokens of each sequence exactly: 16,384 + 2,048 entries of
[kv_heads, 2 * head_dim]. For Qwen4-35B-A3B (2 KV heads, D=256) that is ~36 MiB per layer, ~0.4 GiB
over the 10 attention layers plus the MTP layer, whatever the context length or sequence count.

The tables are direct-mapped by cache slot (``csrc/attention/octave_attn.cu``, "Exact window"):
``entry = slot & (entries - 1)``, valid while its tag equals the slot, and "a lost entry only means
the token is read from the packed cache instead". Upstream's sizes cover 256 sequences x 64 tokens.
Sizing them by ``max_num_seqs`` (window: 32 x 64 entries per sequence, at least 2,048; sinks: 64 x 4
per sequence, at least 256) keeps the last 64 tokens of a 1024-token chunk collision-free in
practice and saves ~0.35 GiB at ``--max-num-seqs 1``.

``EXL3_OCTAVE_WINDOW_ENTRIES`` / ``EXL3_OCTAVE_SINK_ENTRIES`` override the sizes (powers of two);
``EXL3_OCTAVE_TABLES=0`` keeps upstream's.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger("vllm.exl3rocm")


def _pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def table_sizes(max_num_seqs: int) -> tuple[int, int]:
    window = int(os.environ.get("EXL3_OCTAVE_WINDOW_ENTRIES", 0)) or min(16384, max(2048, _pow2(max_num_seqs * 64 * 32)))
    sinks = int(os.environ.get("EXL3_OCTAVE_SINK_ENTRIES", 0)) or min(2048, max(256, _pow2(max_num_seqs * 4 * 64)))
    for name, n in (("window", window), ("sink", sinks)):
        if n & (n - 1):
            raise ValueError(f"Octave {name} table entries must be a power of two, got {n}")
    return window, sinks


def _install_no_exact() -> None:
    """EXL3_OCTAVE_EXACT=0 (experiment): sparse decode ignores the exact tables and reads every selected
    position from the packed cache (measures what the exact window is worth)."""
    from vllm.v1.attention.ops.rocm_octave_rdna4 import hip

    orig = hip.HipOctave.decode_sparse
    if getattr(orig, "_exl3_no_exact", False):
        return

    @functools.wraps(orig)
    def decode_sparse(self, *args, **kwargs):
        kwargs["positions"] = None
        return orig(self, *args, **kwargs)

    decode_sparse._exl3_no_exact = True
    hip.HipOctave.decode_sparse = decode_sparse
    logger.warning("exl3rocm: EXL3_OCTAVE_EXACT=0: Octave sparse decode without exact recent/sink rows")


def _hisparse_drop_wtab(vllm_config) -> bool:
    """True when HiSparse + Octave exact ring will replace vLLM's slot-tagged _wtab/_stab shadow tables."""
    return (
        os.environ.get("EXL3_HISPARSE_DROP_WTAB", "1") != "0"
        and os.environ.get("EXL3_HISPARSE_QSA", "1") != "0"
        and os.environ.get("EXL3_HISPARSE_EXACT", "1") != "0"
        and getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
    )


def restore_shadow_tables(impl, vllm_config) -> None:
    """Restore slot-tagged _wtab/_stab shadow tables on an Octave QSA impl if they were elided at construction."""
    if getattr(impl, "octave_fmt", None) is None:
        return
    wtab = getattr(impl, "_wtab", None)
    if isinstance(wtab, torch.Tensor) and wtab.shape[0] > 0:
        return
    window, sinks = table_sizes(vllm_config.scheduler_config.max_num_seqs)
    device = wtab.device if isinstance(wtab, torch.Tensor) else torch.device("cuda", torch.accelerator.current_device_index())
    dtype = vllm_config.model_config.dtype
    row = (impl.num_kv_heads, 2 * impl.head_size)

    def _alloc(entries: int):
        return (
            torch.zeros((entries, *row), dtype=dtype, device=device),
            torch.full((entries,), -1, dtype=torch.int32, device=device),
            torch.zeros(entries, dtype=torch.int32, device=device),
        )

    impl._wtab, impl._wtags, impl._wlocks = _alloc(window)
    impl._stab, impl._stags, impl._slocks = _alloc(sinks)


def install() -> None:
    if os.environ.get("EXL3_OCTAVE_EXACT", "1") == "0":
        try:
            _install_no_exact()
        except Exception as e:
            logger.warning("exl3rocm: EXL3_OCTAVE_EXACT=0 not applied: %s", e)
    if os.environ.get("EXL3_OCTAVE_TABLES", "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import model  # noqa: F401  (qsa <-> qsa_indexer import cycle)
        from vllm.models.qwen4_exp.amd import qsa
    except Exception as e:  # not a ROCm build, or a vLLM without Qwen4
        logger.debug("exl3rocm: Octave table sizing not installed: %s", e)
        return
    impl = qsa.Qwen4ExpQSAImpl
    if getattr(impl.__init__, "_exl3_octave", False):
        return
    orig = impl.__init__

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config()
        if _hisparse_drop_wtab(cfg):
            if (qsa._OCTAVE_WINDOW_ENTRIES, qsa._OCTAVE_SINK_ENTRIES) != (0, 0):
                logger.info("exl3rocm: HiSparse exact ring active: eliding unused Octave slot-tagged shadow tables "
                            "(EXL3_HISPARSE_DROP_WTAB=0 to keep them)")
                qsa._OCTAVE_WINDOW_ENTRIES, qsa._OCTAVE_SINK_ENTRIES = 0, 0
        else:
            seqs = cfg.scheduler_config.max_num_seqs
            window, sinks = table_sizes(seqs)
            if (window, sinks) != (qsa._OCTAVE_WINDOW_ENTRIES, qsa._OCTAVE_SINK_ENTRIES):
                logger.info("exl3rocm: Octave exact-window tables %d + %d entries per layer (upstream 16384 + 2048) "
                            "for max_num_seqs=%d", window, sinks, seqs)
                qsa._OCTAVE_WINDOW_ENTRIES, qsa._OCTAVE_SINK_ENTRIES = window, sinks
        orig(self, *args, **kwargs)

    __init__._exl3_octave = True
    impl.__init__ = __init__
