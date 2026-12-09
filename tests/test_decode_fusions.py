"""CPU tests for the decode fusions' gating: which Qwen4 blocks take the fused paths (the kernels themselves are
checked on the GPU by experiments/0030-vllm-main/test_moe_decode.py, test_hc_decode.py and test_gemma_norm.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_plugin"))

from exl3rocm import hc_decode, moe_decode  # noqa: E402


class FusedTopKRouter:  # name-matched by moe_decode._eligible
    def __init__(self, **kw):
        self.scoring_func, self.renormalize, self.eplb_state, self.top_k = "softmax", True, None, 8
        self.__dict__.update(kw)


def _block(router=None, gate_shape=(1, 2048), ex=True, **kw):
    experts = NS(H=2048, top_k=8) if ex else None
    runner = NS(routed_experts=NS(exl3_experts=experts), router=router or FusedTopKRouter(),
                routed_scaling_factor=1.0, gate=object())
    shared = NS(expert_gate=NS(weight=torch.empty(gate_shape)))
    b = NS(experts=runner, shared_expert=shared, is_sequence_parallel=False, tp_size=1, ep_size=1,
           enable_eplb=False, replicate_shared_expert=False)
    b.__dict__.update(kw)
    return b


def test_moe_fast_path_accepts_the_qwen4_block():
    assert moe_decode._eligible(_block()) is not None


def test_moe_fast_path_refuses_what_it_does_not_reproduce():
    assert moe_decode._eligible(_block(ex=False)) is None                       # not EXL3 experts
    assert moe_decode._eligible(_block(router=FusedTopKRouter(scoring_func="sigmoid"))) is None
    assert moe_decode._eligible(_block(router=FusedTopKRouter(renormalize=False))) is None
    assert moe_decode._eligible(_block(router=FusedTopKRouter(top_k=4))) is None
    assert moe_decode._eligible(_block(gate_shape=(2, 2048))) is None          # not a single sigmoid gate
    assert moe_decode._eligible(_block(tp_size=2)) is None
    assert moe_decode._eligible(_block(replicate_shared_expert=True)) is None
    b = _block()
    b.experts.routed_scaling_factor = 2.5
    assert moe_decode._eligible(b) is None
    b = _block()
    b.shared_expert = None
    assert moe_decode._eligible(b) is None


class UnquantizedLinearMethod:
    pass


class Exl3LinearMethod:
    pass


def test_hc_plain_weight_only_for_unquantized_fp16():
    w = torch.zeros(8192, 256, dtype=torch.float16)
    assert hc_decode._plain_weight(NS(weight=w, quant_method=UnquantizedLinearMethod())) is w
    assert hc_decode._plain_weight(NS(weight=w, quant_method=Exl3LinearMethod())) is None
    assert hc_decode._plain_weight(NS(weight=w.float(), quant_method=UnquantizedLinearMethod())) is None
    assert hc_decode._plain_weight(NS(weight=w.t(), quant_method=UnquantizedLinearMethod())) is None  # strided


def _hc(up_shape=(8192, 256), lowrank=256, two_stage=0):
    up = NS(weight=torch.zeros(up_shape, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    down = NS(weight=torch.zeros(272, 8192, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    return NS(input_mix_weight_up=up, input_mix_weight_down_block_inject=down, use_combine=True,
              hyper_hidden_size=8192, hidden_size=2048, hc_lowrank=lowrank, hc_count=4,
              hc_two_stage_max_tokens=two_stage)


def test_hc_state_gates_the_up_mix_kernel_and_keeps_fused_down_opt_in():
    ok, w_up, w_down = hc_decode._state(_hc())
    assert ok and w_up is not None
    assert (w_down is not None) == hc_decode.FUSE_DOWN
    assert not hc_decode._state(_hc(up_shape=(8192, 128)))[0]        # up weight shape mismatch
    assert not hc_decode._state(_hc(two_stage=8))[0]                  # vLLM's own two-stage kernel in use


def _deferred(monkeypatch, consumer=True):
    """A deferred MoE combine on a CPU buffer; `launched` counts its launches."""
    monkeypatch.setattr(moe_decode, "_pending", [None])
    monkeypatch.setattr(moe_decode, "_consumer", [consumer])
    monkeypatch.delenv(moe_decode.DEFER_ENV, raising=False)
    out = torch.zeros(1, 2048, dtype=torch.float16)
    launched = []
    assert moe_decode._defer(out, {}, lambda: launched.append(1)) is out
    return out, launched


def test_moe_combine_deferred_only_with_a_consumer_installed(monkeypatch):
    out, launched = _deferred(monkeypatch, consumer=False)
    assert launched == [1] and moe_decode._pending[0] is None             # no HC consumer: combine runs now
    out, launched = _deferred(monkeypatch)
    assert launched == [] and moe_decode._pending[0][0] is out
    monkeypatch.setenv(moe_decode.DEFER_ENV, "0")
    launched2 = []
    moe_decode._defer(out, {}, lambda: launched2.append(1))
    assert launched == [1] and launched2 == [1]                             # =0: the old one flushed, new one runs


def test_deferred_moe_combine_taken_by_its_consumer_only(monkeypatch):
    out, launched = _deferred(monkeypatch)
    assert moe_decode.take_pending(out.view(1, 2048)) is not None and launched == []   # the consumer runs it fused
    assert moe_decode._pending[0] is None
    out, launched = _deferred(monkeypatch)
    assert moe_decode.take_pending(torch.zeros(1, 2048, dtype=torch.float16)) is None   # another tensor: flushed
    assert launched == [1] and moe_decode._pending[0] is None
    out, launched = _deferred(monkeypatch)
    assert moe_decode.take_pending(out[:, :1024]) is None and launched == [1]           # same storage, other shape


def test_deferred_moe_combine_flushed_before_another_block(monkeypatch):
    out, launched = _deferred(monkeypatch)
    moe_decode._defer(torch.zeros(1, 2048, dtype=torch.float16), {}, lambda: None)
    assert launched == [1]                                                  # at most one combine pending
    moe_decode.flush_pending()
    moe_decode.flush_pending()
    assert launched == [1] and moe_decode._pending[0] is None
