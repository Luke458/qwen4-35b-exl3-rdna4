"""CPU tests for EXL3_GDN_DECODE_FUSE's gating: which GDN layers and which batches take the one-launch decode core
(the kernel itself is checked against vLLM's chain on the GPU by experiments/0030-vllm-main/test_gdn_fuse.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_plugin"))

from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata  # noqa: E402

from exl3rocm import gdn_decode_fused as g  # noqa: E402


def _layer(**kw):
    ly = NS(prefix="model.layers.0.linear_attn", gqa_interleaved_layout=False, beta_scale=1.0,
            conv1d=NS(bias=None, weight=torch.zeros(8192, 1, 4)), activation="silu", head_k_dim=128,
            head_v_dim=128, num_k_heads=16, num_v_heads=32, tp_size=1,
            norm=NS(activation="silu", norm_before_gate=True, bias=None), use_replayssm=False)
    ly.__dict__.update(kw)
    return ly


def test_layer_gate_accepts_qwen4_gdn():
    assert g._layer_ok(_layer())


def test_layer_gate_refuses_what_the_kernel_does_not_reproduce():
    assert not g._layer_ok(_layer(gqa_interleaved_layout=True))           # Qwen3-Next layout
    assert not g._layer_ok(_layer(beta_scale=2.0))
    assert not g._layer_ok(_layer(conv1d=NS(bias=torch.zeros(8192), weight=torch.zeros(8192, 1, 4))))
    assert not g._layer_ok(_layer(conv1d=NS(bias=None, weight=torch.zeros(8192, 1, 3))))   # conv width 3
    assert not g._layer_ok(_layer(head_v_dim=256))
    assert not g._layer_ok(_layer(num_v_heads=24))                         # not a multiple of the key heads
    assert not g._layer_ok(_layer(tp_size=2))
    assert not g._layer_ok(_layer(norm=NS(activation="silu", norm_before_gate=False, bias=None)))
    assert not g._layer_ok(_layer(use_replayssm=True))


def _md(**kw):
    d = dict(num_prefills=0, num_prefill_tokens=0, num_decodes=1, num_decode_tokens=1, num_spec_decodes=0,
             num_spec_decode_tokens=0, num_actual_tokens=1,
             non_spec_state_indices_tensor=torch.tensor([3, 0], dtype=torch.int32))
    d.update(kw)
    return GDNAttentionMetadata(**d)


def _plan(monkeypatch, md, num_tokens=1):
    import vllm.forward_context as fc
    ly = _layer()
    monkeypatch.setattr(fc, "get_forward_context", lambda: NS(attn_metadata={ly.prefix: md}))
    return g._decode_plan(ly, num_tokens)


def test_decode_plan_plain_decode(monkeypatch):
    st, cu, acc, n, n_act = _plan(monkeypatch, _md(), num_tokens=2)
    assert st.tolist() == [3] and cu is None and acc is None and n == n_act == 1


def test_decode_plan_spec_verify(monkeypatch):
    md = _md(num_decodes=0, num_decode_tokens=0, num_spec_decodes=1, num_spec_decode_tokens=3, num_actual_tokens=3,
             non_spec_state_indices_tensor=None, spec_sequence_masks=torch.ones(1, dtype=torch.bool),
             spec_state_indices_tensor=torch.tensor([[4, 5, 6]], dtype=torch.int32),
             spec_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
             num_accepted_tokens=torch.tensor([2], dtype=torch.int32))
    st, cu, acc, n, n_act = _plan(monkeypatch, md, num_tokens=4)
    assert st.tolist() == [[4, 5, 6]] and cu.tolist() == [0, 3] and acc.tolist() == [2] and n == 1 and n_act == 3


def test_decode_plan_declines_prefill_mixed_and_missing_metadata(monkeypatch):
    assert _plan(monkeypatch, _md(num_prefills=1, num_prefill_tokens=5, num_actual_tokens=6), 6) is None
    mixed = _md(num_spec_decodes=1, spec_sequence_masks=torch.ones(2, dtype=torch.bool),
                spec_state_indices_tensor=torch.zeros(1, 3, dtype=torch.int32),
                spec_query_start_loc=torch.tensor([0, 3]), num_accepted_tokens=torch.tensor([1]), num_actual_tokens=4)
    assert _plan(monkeypatch, mixed, 4) is None                              # spec and non-spec requests together
    assert _plan(monkeypatch, _md(num_actual_tokens=2), 1) is None           # more actual tokens than rows
    assert _plan(monkeypatch, None) is None                                  # profiling / warmup run


class UnquantizedLinearMethod:  # stands in for vLLM's (matched by class name)
    pass


class OtherMethod:
    pass


def _ba_layer(qm=UnquantizedLinearMethod, w=None, bias=None):
    w = torch.zeros(64, 2048, dtype=torch.float16) if w is None else w
    return _layer(in_proj_ba=NS(quant_method=qm(), weight=w, bias=bias))


def test_ba_fold_takes_only_a_plain_fp16_weight():
    assert g._ba_weight(_ba_layer()) is not None
    assert g._ba_weight(_ba_layer(qm=OtherMethod)) is None                           # quantized in_proj_ba
    assert g._ba_weight(_ba_layer(w=torch.zeros(64, 2048, dtype=torch.bfloat16))) is None
    assert g._ba_weight(_ba_layer(w=torch.zeros(2048, 64, dtype=torch.float16).t())) is None   # not contiguous
    assert g._ba_weight(_ba_layer(w=torch.zeros(32, 2048, dtype=torch.float16))) is None      # not 2 * HV rows
    assert g._ba_weight(_ba_layer(w=torch.zeros(64, 1536, dtype=torch.float16))) is None      # hidden not 2^n
    assert g._ba_weight(_ba_layer(bias=torch.zeros(64, dtype=torch.float16))) is None
