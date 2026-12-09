"""CPU unit tests for Phase 1A plugin fusions:
- hc_decode: W8A16 per-row int8 quantization and _quantize_hc_up/_state gating
- qwen4.linear_dense_tail: zero-copy exl3_gemv_mr_fused dispatch and active_tail propagation
- gdn_spec_decode: ROCm fp16 fused GDN MTP eligibility checks
- qsa_indexer_fused: fused indexer gating and mul_sigmoid fallback
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_plugin"))

from exl3rocm import gdn_spec_decode, hc_decode, qsa_indexer_fused  # noqa: E402

# Match tests/test_mr_dispatch.py's module path so torch.library custom ops aren't double-registered.
ops = importlib.import_module("vllm_plugin.exl3rocm.ops")
qwen4 = importlib.import_module("vllm_plugin.exl3rocm.qwen4")


class UnquantizedLinearMethod:
    pass


class Exl3LinearMethod:
    pass


def test_hc_quantize_up_weight_int8_roundtrip_and_zero_row():
    torch.manual_seed(0)
    w = (torch.randn(64, 256) * 0.1).half()
    w[7].zero_()
    wq, sc = hc_decode.quantize_up_weight_int8(w)
    assert wq.shape == (64, 256) and wq.dtype == torch.int8 and wq.is_contiguous()
    assert sc.shape == (64,) and sc.dtype == torch.float16 and sc.is_contiguous()
    deq = wq.float() * sc.float()[:, None]
    rel = float((w.float() - deq).norm() / w.float().norm())
    assert rel < 1e-2
    assert bool((deq[7] == 0).all()) and torch.isfinite(sc).all()


def test_hc_state_recognizes_quantized_up_pair():
    w = torch.randn(8192, 256, dtype=torch.float16)
    wq, sc = hc_decode.quantize_up_weight_int8(w)
    up = NS(weight=torch.empty(0, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    down = NS(weight=torch.zeros(272, 8192, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    hc = NS(
        input_mix_weight_up=up,
        input_mix_weight_down_block_inject=down,
        use_combine=True,
        hyper_hidden_size=8192,
        hidden_size=2048,
        hc_lowrank=256,
        hc_count=4,
        hc_two_stage_max_tokens=0,
        _exl3_up_int8=(wq, sc),
    )
    ok, w_up, _ = hc_decode._state(hc)
    assert ok and isinstance(w_up, tuple) and w_up[0] is wq and w_up[1] is sc


def test_hc_quantize_up_skips_cpu_or_disabled(monkeypatch):
    up = NS(weight=torch.zeros(8192, 256, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    hc = NS(
        input_mix_weight_up=up,
        hyper_hidden_size=8192,
        hidden_size=2048,
        hc_lowrank=256,
        hc_count=4,
        hc_two_stage_max_tokens=0,
    )
    # CPU tensor is skipped (only quantizes loaded CUDA weights)
    hc_decode._quantize_hc_up(hc)
    assert "_exl3_up_int8" not in hc.__dict__


class _FakeExtTail:
    def __init__(self, mrf_take=True):
        self.mrf_take = mrf_take
        self.calls = []

    def exl3_gemv_mr_fused(self, x, B, C, suh, svh, K, mcg, mul1, bszm, counters):
        self.calls.append(("mrf", x.shape[0], C.data_ptr(), C.stride(), bszm))
        if not self.mrf_take:
            return False
        C.fill_(3.0)
        return True

    def exl3_gemm(self, x, trellis, y, suh, xh, svh, *a):
        self.calls.append(("gemm", x.shape[0], y.data_ptr(), y.stride()))
        y.fill_(4.0)

    def exl3_gemv_mr_supported(self, *a):
        return False


def _tail_fixtures(k=256, n=256, t=16, K=6):
    trellis = torch.zeros(k // 16, n // 16, 16 * K, dtype=torch.int16)
    suh = torch.ones(k, dtype=torch.float16)
    svh = torch.ones(n, dtype=torch.float16)
    tail = torch.zeros(t, k, dtype=torch.float16)
    tail[:4] = 0.5
    return trellis, suh, svh, tail


def test_linear_dense_tail_zero_copy_mrf_and_active_tail(monkeypatch):
    ext = _FakeExtTail(mrf_take=True)
    monkeypatch.setattr(ops, "_ext", ext)
    monkeypatch.setattr(ops, "_MRF_ON", True)
    ops._mr_counters.clear()

    # Replace Triton tail kernel with a CPU stub that records (grid, args)
    tail_launches = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def launch(x, tail, y, n0, t_act, t_tot, k, sx, st, sy, **kw):
                tail_launches.append((grid, n0, t_act, t_tot, kw))
                y[:, n0:n0 + t_act].copy_((x.float() @ tail[:t_act].float().T).half())
                if t_tot > t_act:
                    y[:, n0 + t_act:n0 + t_tot].zero_()
            return launch

    monkeypatch.setattr(qwen4, "_tail_kernel", lambda: _FakeKernel())
    tr, su, sv, tail = _tail_fixtures()
    x = torch.ones(3, 256, dtype=torch.float16)
    y = qwen4.linear_dense_tail(x, tr, su, sv, 6, True, False, tail, active_tail=4)

    assert y.shape == (3, 272)
    assert len(ext.calls) == 1 and ext.calls[0][0] == "mrf"
    # Zero-copy: C wrote directly into y[:, :256] (same base pointer, stride (272, 1))
    assert ext.calls[0][2] == y.data_ptr()
    assert ext.calls[0][3] == (272, 1)
    assert bool((y[:, :256] == 3.0).all())
    assert len(tail_launches) == 1 and tail_launches[0][0] == (3, 4)
    assert tail_launches[0][2] == 4 and tail_launches[0][3] == 16
    assert bool((y[:, 256:260] == 128.0).all())
    assert bool((y[:, 260:] == 0.0).all())


def test_linear_dense_tail_zero_copy_rowwise_fallback(monkeypatch):
    ext = _FakeExtTail(mrf_take=False)
    monkeypatch.setattr(ops, "_ext", ext)
    monkeypatch.setattr(ops, "_MRF_ON", True)
    ops._mr_counters.clear()
    monkeypatch.setattr(qwen4, "_tail_kernel", lambda: None)

    tr, su, sv, tail = _tail_fixtures()
    x = torch.ones(2, 256, dtype=torch.float16)
    y = qwen4.linear_dense_tail(x, tr, su, sv, 6, True, False, tail, active_tail=4)

    assert [c[0] for c in ext.calls] == ["mrf", "gemm", "gemm"]
    # Row 0 wrote into y[0:1, :256] at y.data_ptr()
    assert ext.calls[1][2] == y.data_ptr()
    assert bool((y[:, :256] == 4.0).all())
    assert bool((y[:, 256:260] == 128.0).all())
    assert bool((y[:, 260:] == 0.0).all())


def test_qsa_can_use_fused_index_gating():
    def make(use_fused=True, km_shape=(2, 2), cache_rope=False, rope_off=128, cs_w=64, pos_2d=False, mrope=(11, 11, 10)):
        idx = NS(
            use_fused_pre_indexer=use_fused,
            index_head_dim=128,
            raw_key_cache=NS(cache_rope_positions=cache_rope, rope_position_offset=rope_off),
            rotary_emb=NS(mrope_section=mrope, cos_sin_cache=torch.empty(16, cs_w)),
        )
        raw_m = NS()
        comp_m = NS(k_work_metadata=None if km_shape is None else torch.zeros(km_shape, dtype=torch.int32))
        pos = torch.zeros((3, 4), dtype=torch.int64) if pos_2d else torch.zeros(4, dtype=torch.int64)
        return idx, raw_m, comp_m, pos

    assert qsa_indexer_fused._can_use_fused_index(*make())
    assert qsa_indexer_fused._can_use_fused_index(*make(cache_rope=True, rope_off=128, pos_2d=True))
    assert not qsa_indexer_fused._can_use_fused_index(*make(use_fused=False))
    assert not qsa_indexer_fused._can_use_fused_index(*make(km_shape=None))
    assert not qsa_indexer_fused._can_use_fused_index(*make(km_shape=(0, 2)))
    assert not qsa_indexer_fused._can_use_fused_index(*make(cache_rope=True, rope_off=64))
    assert not qsa_indexer_fused._can_use_fused_index(*make(cs_w=32))
    assert not qsa_indexer_fused._can_use_fused_index(*make(pos_2d=True, mrope=None))


def test_mul_sigmoid_fallback_on_mismatch():
    x = torch.randn(2, 16, dtype=torch.float16)
    g = torch.randn(2, 16, dtype=torch.float32)
    y = qsa_indexer_fused.mul_sigmoid(x, g)
    assert torch.allclose(y, x * torch.sigmoid(g))


def test_gdn_fp16_support_check(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgdn
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(qgdn, "supports_fused_mtp_decode", lambda: True)

    def make_layer(kdim=128, vdim=128, act="silu", conv_dt=torch.float16, state_dt=torch.float32,
                   interleaved=False, beta=1.0):
        return NS(
            beta_scale=beta,
            A_log=torch.zeros(32, dtype=torch.float32),
            gqa_interleaved_layout=interleaved,
            head_k_dim=kdim,
            head_v_dim=vdim,
            norm=NS(activation=act, norm_before_gate=True, bias=None),
            get_state_dtype=lambda: (conv_dt, state_dt),
        )

    cfg = NS(model_config=NS(dtype=torch.float16))
    assert gdn_spec_decode._fp16_fused_gdn_supported(make_layer(), cfg)
    assert not gdn_spec_decode._fp16_fused_gdn_supported(make_layer(kdim=64), cfg)
    assert not gdn_spec_decode._fp16_fused_gdn_supported(make_layer(interleaved=True), cfg)
    assert not gdn_spec_decode._fp16_fused_gdn_supported(make_layer(beta=2.0), cfg)
    assert not gdn_spec_decode._fp16_fused_gdn_supported(make_layer(), NS(model_config=NS(dtype=torch.float32)))
    assert hasattr(qgdn, "QwenGatedDeltaNetAttention")


def test_moe_dedup_gating_and_mrf_max(monkeypatch):
    if "exllamav3_ext" not in sys.modules:
        monkeypatch.setitem(sys.modules, "exllamav3_ext", NS())
    from exl3rocm import moe_ops

    assert ops.MRF_MAX >= 8
    ex = NS(
        top_k=8,
        E=256,
        gu_fusable=True,
        cb_gate=(True, False),
        cb_down=(True, False),
    )
    can = moe_ops.Exl3Experts._can_dedup
    monkeypatch.setattr(moe_ops, "_MOE_DEDUP", True)
    monkeypatch.setattr(moe_ops, "_MOE_DEDUP_MIN_T", 2)
    monkeypatch.setattr(moe_ops, "ext", NS(exl3_mgemv_dedup=object()))
    assert not can(ex, 1)
    assert can(ex, 2) and can(ex, 3) and can(ex, 4) and can(ex, 8)
    assert not can(ex, 9)
    monkeypatch.setattr(moe_ops, "_MOE_DEDUP", False)
    assert not can(ex, 3)
    monkeypatch.setattr(moe_ops, "_MOE_DEDUP", True)
    monkeypatch.setattr(moe_ops, "ext", NS())  # old extension without exl3_mgemv_dedup
    assert not can(ex, 3)


def test_w8a16_g128_quantize_and_cpu_linear():
    w8a16 = importlib.import_module("vllm_plugin.exl3rocm.w8a16_linear")
    torch.manual_seed(42)
    w = (torch.randn(64, 256) * 0.1).half()
    w[3, 128:] = 0.0
    b = (torch.randn(64) * 0.05).half()
    wq, sc_t = w8a16.quantize_w8a16_g128(w)
    assert wq.shape == (64, 256) and wq.dtype == torch.int8 and wq.is_contiguous()
    assert sc_t.shape == (2, 64) and sc_t.dtype == torch.float16 and sc_t.is_contiguous()
    x = (torch.randn(3, 256) * 0.1).half()
    y = torch.ops.exl3rocm.w8a16_g128_linear(x, wq, sc_t, b)
    ref = torch.nn.functional.linear(x, w, b)
    rel = float((y.float() - ref.float()).norm() / ref.float().norm())
    assert y.shape == (3, 64) and y.dtype == torch.float16 and rel < 1.5e-2
    # Empty M=0 shape
    y0 = torch.ops.exl3rocm.w8a16_g128_linear(x[:0], wq, sc_t, None)
    assert y0.shape == (0, 64)


def test_dflash_zero_clone_tap(monkeypatch):
    dflash = importlib.import_module("vllm_plugin.exl3rocm.dflash")
    buf = torch.randn(4, 16, dtype=torch.float16)
    out = []
    hc_fp16 = NS(hc_two_stage_max_tokens=0)
    monkeypatch.setenv("EXL3_DFLASH_ZERO_CLONE", "1")
    wrapped = dflash._wrap_tap(lambda: (None, buf, None), out, hc=hc_fp16)
    wrapped()
    assert len(out) == 1 and out[0].data_ptr() == buf.data_ptr()

    # Two-stage HC must still clone
    out.clear()
    hc_two = NS(hc_two_stage_max_tokens=16)
    wrapped2 = dflash._wrap_tap(lambda: (None, buf, None), out, hc=hc_two)
    wrapped2()
    assert len(out) == 1 and out[0].data_ptr() != buf.data_ptr()

    # Kill switch restores cloning
    out.clear()
    monkeypatch.setenv("EXL3_DFLASH_ZERO_CLONE", "0")
    wrapped()
    assert len(out) == 1 and out[0].data_ptr() != buf.data_ptr()


def test_mrf_hetero_width_grouping(monkeypatch):
    class _HeteroExt:
        EXL3_GEMV_MR_FUSED_HETERO = True

        def __init__(self):
            self.calls = []

        def exl3_gemv_mr_fused_supported(self, m, k, n, K, mcg, mul1):
            return True

        def exl3_gemv_mr_fused(self, x, B, C, suh, svh, K, mcg, mul1, bszm, counters):
            widths = [s.shape[0] for s in svh]
            self.calls.append((x.shape[0], widths, bszm))
            C[:, :sum(widths)] = 1.0
            return True

    ext = _HeteroExt()
    monkeypatch.setattr(ops, "_ext", ext)
    monkeypatch.setattr(ops, "_MRF_ON", True)
    monkeypatch.setattr(ops, "_MRF_HETERO", True)
    ops._mr_counters.clear()

    def mk(n):
        return (
            torch.zeros(256 // 16, n // 16, 16 * 4, dtype=torch.int16),
            torch.ones(256, dtype=torch.float16),
            torch.ones(n, dtype=torch.float16),
        )

    a, b, c = mk(512), mk(256), mk(128)
    x = torch.randn(6, 256, dtype=torch.float16)
    y = ops.exl3_linear_groups(x, [a[0], b[0], c[0]], [a[1], b[1], c[1]], [a[2], b[2], c[2]], [4, 4, 4], True, False)
    assert y.shape == (6, 896) and bool((y == 1.0).all())
    assert ext.calls == [(6, [512, 256, 128], 1)]

    # Kill switch splits back to per-width launches
    ext.calls.clear()
    monkeypatch.setattr(ops, "_MRF_HETERO", False)
    ops.exl3_linear_groups(x, [a[0], b[0], c[0]], [a[1], b[1], c[1]], [a[2], b[2], c[2]], [4, 4, 4], True, False)
    assert ext.calls == [(6, [512], 1), (6, [256], 1), (6, [128], 1)]


def test_hc_quantize_down_skips_cpu_and_exl3(monkeypatch):
    # CPU tensor is skipped (only quantizes loaded CUDA weights)
    down = NS(weight=torch.zeros(272, 8192, dtype=torch.float16), quant_method=UnquantizedLinearMethod())
    hc = NS(use_combine=True, input_mix_weight_down_block_inject=down)
    hc_decode._quantize_hc_down(hc)
    assert "_exl3_down_int8" not in hc.__dict__

    # EXL3 down projection is skipped
    down_exl3 = NS(weight=torch.zeros(272, 8192, dtype=torch.float16), quant_method=Exl3LinearMethod())
    hc2 = NS(use_combine=True, input_mix_weight_down_block_inject=down_exl3)
    hc_decode._quantize_hc_down(hc2)
    assert "_exl3_down_int8" not in hc2.__dict__


def test_dflash2_compute_candidates_draft_vocab_remap(monkeypatch):
    dflash = importlib.import_module("vllm_plugin.exl3rocm.dflash")
    plugin = importlib.import_module("vllm_plugin.exl3rocm.plugin")
    from vllm.model_executor.models import qwen3_dflash2

    dflash._patch_dflash2_draft_vocab()

    # Fake lm_head with draft columns [0..7] U [24..27] (total vocab 28, pruned to 12 cols)
    cols = torch.tensor(list(range(8)) + list(range(24, 28)), dtype=torch.int64)
    lm = NS(exl3_draft_groups=(0, 2), exl3_draft_cols=cols, exl3_n=[8, 16, 4], tp_size=1)
    # Scores for 2 tokens over the 12 pruned cols; col idx 9 -> global id 25 has highest logit
    sub_logits = torch.tensor([
        [0.1, 0.2, 5.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 9.0, 2.0, 3.0],
        [4.0, 0.1, 0.2, 8.0, 0.3, 0.4, 0.5, 0.6, 7.0, 0.2, 0.1, 6.0],
    ], dtype=torch.float16)
    monkeypatch.setattr(plugin, "_draft_logits", lambda _lm, _h: sub_logits)

    fake_self = NS(
        lm_head=lm,
        candidate_logits_processor=NS(org_vocab_size=28, scale=0.5, soft_cap=None),
        model=NS(candidate_selector=NS(top_k=3)),
    )
    ids, vals = qwen3_dflash2.DFlash2Qwen3ForCausalLM.compute_candidates(fake_self, torch.zeros(2, 16))
    assert ids.dtype == torch.int64 and vals.dtype == torch.float32
    assert ids.tolist() == [[25, 2, 27], [3, 24, 27]]
    assert torch.allclose(vals, torch.tensor([[4.5, 2.5, 1.5], [4.0, 3.5, 3.0]]))


def test_moe_dedup_shared_dispatch_and_kill_switch(monkeypatch):
    moe_decode = importlib.import_module("vllm_plugin.exl3rocm.moe_decode")

    class _ExtBoth:
        def exl3_moe_shared_mgemv_supported(self, k, n, kr, ks, mcg, mul1):
            return mcg and not mul1 and kr in (2, 3, 4) and ks in (6, 7)

        def exl3_moe_shared_mgemv(self, *a, **kw):
            return True

        def exl3_mgemv_dedup_shared_supported(self, k, n, kr, ks, mcg, mul1):
            return mcg and not mul1 and kr in (2, 3, 4) and ks in (6, 7)

        def exl3_mgemv_dedup_shared(self, *a, **kw):
            return True

    class _ExtNoMR:
        def exl3_moe_shared_mgemv_supported(self, k, n, kr, ks, mcg, mul1):
            return True

        def exl3_moe_shared_mgemv(self, *a, **kw):
            return True

    ex = NS(
        H=2048, I=512, E=256, top_k=8,
        K_gate=3, K_down=3, gu_fusable=True,
        cb_gate=(True, False), cb_up=(True, False), cb_down=(True, False),
        _can_dedup=lambda T: 2 <= T <= 8,
    )
    gu = NS(
        exl3_K=[6, 6], exl3_n=[512, 512], exl3_is_mcg=True, exl3_is_mul1=False,
        exl3_mgemm_ptrs=(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)),
    )
    dn = NS(
        exl3_K=[6], exl3_n=[2048], exl3_is_mcg=True, exl3_is_mul1=False,
        exl3_trellis_0=torch.zeros((512 // 16, 2048 // 16, 16 * 6), dtype=torch.int16),
        exl3_suh_0=torch.zeros(512, dtype=torch.float16),
        exl3_svh_0=torch.zeros(2048, dtype=torch.float16),
    )

    moe_decode._sf_buffers.clear()
    monkeypatch.setenv("EXL3_MOE_DEDUP_SHARED", "1")
    sf = moe_decode._SharedFused(ex, gu, dn, _ExtBoth())
    assert sf.has_dedup_shared is True
    assert sf.can_mr(ex, 1) is False
    assert sf.can_mr(ex, 2) is True
    assert sf.can_mr(ex, 6) is True
    assert sf.can_mr(ex, 8) is True
    assert sf.can_mr(ex, 9) is False

    # Kill switch disables T>=2 fused path while keeping T=1 alive
    monkeypatch.setenv("EXL3_MOE_DEDUP_SHARED", "0")
    sf_off = moe_decode._SharedFused(ex, gu, dn, _ExtBoth())
    assert sf_off.has_dedup_shared is False
    assert sf_off.can_mr(ex, 4) is False

    # Extension without exl3_mgemv_dedup_shared degrades gracefully
    monkeypatch.setenv("EXL3_MOE_DEDUP_SHARED", "1")
    sf_old = moe_decode._SharedFused(ex, gu, dn, _ExtNoMR())
    assert sf_old.has_dedup_shared is False
    assert sf_old.can_mr(ex, 4) is False


def test_w8a16_rows_kernel_only_for_the_few_row_hc_down_shape(monkeypatch):
    w8a16 = importlib.import_module("vllm_plugin.exl3rocm.w8a16_linear")
    monkeypatch.delenv(w8a16.ROWS_ENV, raising=False)
    assert all(w8a16._use_rows(m, 272, 8192) for m in (1, 2, 3))      # Qwen4 HC down at plain / MTP-2 decode
    assert not w8a16._use_rows(4, 272, 8192)                            # measured even at 4 rows, slower at 6+
    assert not w8a16._use_rows(1, 2048, 2048)                           # DFlash2 drafter shapes keep WMMA
    assert not w8a16._use_rows(1, 272, 6144)                            # 48 groups: tl.arange needs a power of 2
    assert not w8a16._use_rows(1, 272, 16384)
    monkeypatch.setenv(w8a16.ROWS_ENV, "0")
    assert not w8a16._use_rows(1, 272, 8192)
