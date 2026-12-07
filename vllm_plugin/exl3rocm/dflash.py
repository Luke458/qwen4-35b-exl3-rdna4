"""DFlash2 drafter taps for Qwen4 (``--speculative-config '{"method": "dflash", "model": ...}'``).

A DFlash/DFlash2 drafter reads hidden states of a few target layers (``dflash_config.target_layer_ids``).
vLLM collects them through the EAGLE-3 interface (``SupportsEagle3``): the runner calls
``set_aux_hidden_state_layers`` with ``target_layer_ids + 1`` and the forward returns
``(hidden_states, [aux, ...])``. vLLM's Qwen4 model (``vllm/models/qwen4_exp/amd/model.py``) does not
implement that interface, so this module adds it.

Which tensor: Qwen4 carries ``hc_count`` residual streams (hyper-connections), so "the hidden state of
layer L" is ambiguous. The Qwen4 DFlash2 checkpoint (RadixArk/Qwen4-35B-A3B-Dflash2, trained with
SGLang's Qwen4 taps) reads each tap layer's *next* layer input after the hyper-connection mix and the
per-stream GemmaRMSNorm, right before its attention: ``block_input`` of
``layers[L + 1].attn_hyper_connection.mix`` / ``combine_and_mix``, shape [tokens, hidden]. (Strata's
docs/QWEN4_35B.md section 13 documents the same choice as ``--draft-tap block-input``.) vLLM's ``+1``
already names that layer, so the taps wrap the attention-side hyper-connection of the requested layers.

Also here, for the drafter itself:
- its embedding and lm_head share the EXL3 target's (placeholders instead of a dense 970 MiB lm_head copy);
- the Qwen4 config guard accepts the "dflash" method;
- the drafter runs in fp16 with its residual stream scaled by 1/64 (bf16-trained, it overflows fp16 otherwise);
- the candidate selector's two codebooks (242 MiB) live in pinned host memory.

Measured on the 16 GB card (2026-12-07, docs/QWEN4.md "DFlash2"): it works, but with 2-3 draft tokens it does
not beat MTP-1 overall (faster on code, slower on prose), so no serve profile uses it.
``EXL3_DFLASH_TAPS=0`` leaves the model untouched.
"""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger("vllm.exl3rocm")


def _decoder(model):
    lm = getattr(model, "language_model", None)
    return (lm if lm is not None else model).model


def _wrap_tap(fn, out: list):
    @functools.wraps(fn)
    def tapped(*args, **kwargs):
        result = fn(*args, **kwargs)
        # block_input may live in a reused workspace; the drafter reads it after the whole forward
        out.append(result[1].clone())
        return result

    tapped._exl3_tap = True
    return tapped


def set_aux_hidden_state_layers(self, layers) -> None:
    dec = _decoder(self)
    taps = tuple(sorted(set(int(i) for i in layers)))
    if any(i < 0 or i >= len(dec.layers) for i in taps):
        raise ValueError(f"DFlash taps {taps} outside the model's {len(dec.layers)} layers")
    out = getattr(dec, "_exl3_tap_out", None)
    if out is None:
        out = dec._exl3_tap_out = []
    for i in taps:
        hc = dec.layers[i].attn_hyper_connection
        for name in ("mix", "combine_and_mix"):
            fn = getattr(hc, name)
            if not getattr(fn, "_exl3_tap", False):
                setattr(hc, name, _wrap_tap(fn, out))
    dec._exl3_taps = taps
    logger.info("exl3rocm: DFlash taps at the attention input of layers %s (after the HC mix)", list(taps))


def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
    raise RuntimeError("Qwen4 DFlash taps come from the drafter's dflash_config.target_layer_ids")


def _wrap_forward(orig):
    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        dec = _decoder(self)
        taps = getattr(dec, "_exl3_taps", None)
        if not taps:
            return orig(self, *args, **kwargs)
        out = dec._exl3_tap_out
        out.clear()
        hidden = orig(self, *args, **kwargs)
        from vllm.sequence import IntermediateTensors

        if isinstance(hidden, IntermediateTensors):
            out.clear()
            return hidden
        if len(out) != len(taps):
            n = len(out)
            out.clear()
            raise RuntimeError(f"DFlash taps: captured {n} of {len(taps)} layers (a fused forward skipped the "
                               "hyper-connection mix?)")
        aux = list(out)
        out.clear()
        return hidden, aux

    forward._exl3_dflash = True
    return forward


def _allow_dflash_method() -> None:
    """vLLM's Qwen4 config check accepts only the native MTP and n-gram proposers; let ``dflash``
    through (the check is skipped for it, everything else in it still runs)."""
    from vllm.model_executor.models import config as mc

    cls = getattr(mc, "Qwen4ExpForConditionalGenerationConfig", None)
    if cls is None or getattr(cls.verify_and_update_config, "_exl3_dflash", False):
        return
    orig = cls.verify_and_update_config

    def verify_and_update_config(vllm_config) -> None:
        spec = vllm_config.speculative_config
        if spec is None or spec.method != "dflash":
            return orig(vllm_config)
        vllm_config.speculative_config = None
        try:
            orig(vllm_config)
        finally:
            vllm_config.speculative_config = spec

    verify_and_update_config._exl3_dflash = True
    cls.verify_and_update_config = staticmethod(verify_and_update_config)


_EXL3_TARGET = {"on": False}


def _target_is_exl3() -> bool:
    """The drafter is built under its own model/quant config, so remember whether the target asked
    Exl3Config for its layers (it is always built first)."""
    return _EXL3_TARGET["on"]


def _note_exl3_target(plugin) -> None:
    orig = plugin.Exl3Config.get_quant_method
    if getattr(orig, "_exl3_dflash", False):
        return

    @functools.wraps(orig)
    def get_quant_method(self, layer, prefix):
        _EXL3_TARGET["on"] = True
        return orig(self, layer, prefix)

    get_quant_method._exl3_dflash = True
    plugin.Exl3Config.get_quant_method = get_quant_method


def _drafter_placeholders() -> None:
    """The DFlash drafter builds a full fp16 ``embed_tokens`` and ``lm_head`` (248320 x 2048, ~0.95 GiB
    each) that vLLM then replaces with the target's (the drafter declares neither as its own). Build
    them as 0-size placeholders instead, as the MTP drafter's (``SharedPlaceholderMethod``): any use
    raises, so a vLLM that stopped sharing them fails loudly instead of running a garbage head."""
    if os.environ.get("EXL3_DRAFTER_PLACEHOLDERS", "1") == "0":
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.model_executor.models import qwen3_dflash

    from . import plugin

    _note_exl3_target(plugin)
    drafter = qwen3_dflash.DFlashQwen3ForCausalLM
    if not getattr(drafter.__init__, "_exl3_dflash", False):
        orig_init = drafter.__init__

        @functools.wraps(orig_init)  # vLLM inspects the signature for vllm_config
        def __init__(self, *args, **kwargs):
            if getattr(self.__class__, "has_own_lm_head", False) or getattr(self.__class__, "has_own_embed_tokens", False):
                return orig_init(self, *args, **kwargs)
            prev = plugin._BUILDING_DRAFTER["on"], plugin._BUILDING_DRAFTER.get("dflash", False)
            plugin._BUILDING_DRAFTER["on"] = plugin._BUILDING_DRAFTER["dflash"] = True
            try:
                orig_init(self, *args, **kwargs)
            finally:
                plugin._BUILDING_DRAFTER["on"], plugin._BUILDING_DRAFTER["dflash"] = prev

        __init__._exl3_dflash = True
        drafter.__init__ = __init__

    orig = VocabParallelEmbedding.__init__
    if getattr(orig, "_exl3_dflash", False):
        return

    @functools.wraps(orig)
    def vpe_init(self, *args, **kwargs):
        if plugin._BUILDING_DRAFTER.get("dflash") and (type(self) is VocabParallelEmbedding or isinstance(self, ParallelLMHead)):
            # The drafter is built under its own config (no quant_config), so pass the placeholder as
            # the quant_method keyword. (Not via inspect.signature: earlier hooks wrap this __init__ as
            # (*args, **kwargs), so a bound "quant_method" would be dropped.) quant_config is the 6th
            # positional parameter of VocabParallelEmbedding.__init__ after self.
            qc = args[5] if len(args) > 5 else kwargs.get("quant_config")
            if _target_is_exl3() and qc is None and kwargs.get("quant_method") is None:
                kwargs["quant_method"] = plugin.SharedPlaceholderMethod(None)
        return orig(self, *args, **kwargs)

    vpe_init._exl3_dflash = True
    VocabParallelEmbedding.__init__ = vpe_init


def _host_codebooks(model) -> None:
    """DFlash2's candidate selector keeps two [vocab, rank] codebooks (2 x 121 MiB fp16 for Qwen4)
    but a draft step reads only the rows of its ~16 candidates per position. Keep them in pinned host
    memory and let the selector kernel read them through a UVA view (fixed address, safe in captured
    graphs), as HostEmbeddingMethod does for the input embedding. ``EXL3_DFLASH_HOST_CODEBOOKS=0``
    keeps them on the GPU."""
    if os.environ.get("EXL3_DFLASH_HOST_CODEBOOKS", "1") == "0":
        return
    import torch
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    sel = getattr(getattr(model, "model", None), "candidate_selector", None)
    if sel is None or getattr(sel, "_exl3_host_codebooks", False):
        return
    moved = 0
    sel._exl3_host = {}
    for name in ("predecessor_codebook", "successor_codebook"):
        p = getattr(sel, name)
        if not p.is_cuda:
            continue
        host = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True)
        host.copy_(p.detach())
        sel._exl3_host[name] = host  # keeps the pinned pages alive
        setattr(sel, name, torch.nn.Parameter(get_accelerator_view_from_cpu_tensor(host), requires_grad=False))
        moved += host.numel() * host.element_size()
        del p
    sel._exl3_host_codebooks = True
    torch.cuda.empty_cache()
    logger.info("exl3rocm: DFlash candidate codebooks in pinned host memory (%.0f MiB of VRAM freed)", moved / 2**20)


def _residual_scale_fix() -> None:
    """Run a bf16-trained DFlash drafter in fp16 (the target's dtype) without overflow.

    The Qwen4 DFlash2 drafter's layer-0 MLP produces activations past fp16's 65504 (its down_proj
    input reaches ~7e3; the output overflows to inf/NaN, so every draft is rejected). Every residual
    contribution of a DFlash layer is linear in its o_proj / down_proj output (the grouped-conv
    ``finish`` is linear in its input) and every norm on the residual stream is an RMSNorm, so the
    whole residual stream can carry a constant factor 1/s exactly: scale the input embeddings, the
    o_proj and down_proj weights by 1/s and the residual norms' epsilon by 1/s^2. The final norm
    removes the factor before the candidate head. ``EXL3_DFLASH_SCALE`` (default 64; 1 = off)."""
    scale = float(os.environ.get("EXL3_DFLASH_SCALE", "64") or 1)
    import torch
    from vllm.model_executor.models import qwen3_dflash
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dsp

    model_cls = qwen3_dflash.DFlashQwen3Model
    if not getattr(model_cls.forward, "_exl3_dflash", False):
        orig_fwd = model_cls.forward

        @functools.wraps(orig_fwd)
        def forward(self, input_ids, positions, input_embeds=None):
            s = getattr(self, "_exl3_residual_scale", 1.0)
            if s != 1.0:
                if input_embeds is None:
                    input_embeds = self.embed_input_ids(input_ids)
                input_embeds = input_embeds * (1.0 / s)
            return orig_fwd(self, input_ids, positions, input_embeds)

        forward._exl3_dflash = True
        model_cls.forward = forward

    spec_cls = dsp.DFlashSpeculator
    if getattr(spec_cls.load_model, "_exl3_dflash", False):
        return
    orig_load = spec_cls.load_model

    @functools.wraps(orig_load)
    def load_model(self, target_model):
        orig_load(self, target_model)
        _host_codebooks(self.model)
        inner = getattr(self.model, "model", None)
        if scale == 1 or not isinstance(inner, model_cls) or getattr(inner, "_exl3_residual_scale", 1.0) != 1.0:
            return
        dtype = next(inner.layers[0].parameters()).dtype
        if dtype != torch.float16:
            return
        with torch.no_grad():
            for layer in inner.layers:
                layer.self_attn.o_proj.weight.mul_(1.0 / scale)
                layer.mlp.down_proj.weight.mul_(1.0 / scale)
                for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                    norm.variance_epsilon /= scale * scale
            inner.norm.variance_epsilon /= scale * scale
        inner._exl3_residual_scale = scale
        logger.info("exl3rocm: DFlash drafter runs in fp16 with its residual stream scaled by 1/%g", scale)

    load_model._exl3_dflash = True
    spec_cls.load_model = load_model


def install() -> None:
    if os.environ.get("EXL3_DFLASH_TAPS", "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import model as m
    except Exception as e:  # not a ROCm build, or a vLLM without Qwen4
        logger.debug("exl3rocm: DFlash taps not installed: %s", e)
        return
    _allow_dflash_method()
    _drafter_placeholders()
    _residual_scale_fix()
    for cls in (m.Qwen4ExpForCausalLM, m.Qwen4ExpForConditionalGeneration):
        if getattr(cls.forward, "_exl3_dflash", False):
            continue
        cls.supports_eagle3 = True
        cls.has_own_lm_head = False
        cls.has_own_embed_tokens = False
        cls.set_aux_hidden_state_layers = set_aux_hidden_state_layers
        cls.get_eagle3_default_aux_hidden_state_layers = get_eagle3_default_aux_hidden_state_layers
        cls.forward = _wrap_forward(cls.forward)
