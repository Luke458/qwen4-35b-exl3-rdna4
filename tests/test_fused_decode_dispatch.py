"""Dispatch of the one-token fused launches (fork patches 0009 and 0010) with fake extensions (CPU): the grouped
GEMV for a module of mixed-width matrices (ops.exl3_linear_groups at M=1), and the eligibility checks of the MoE
block's fused shared-expert path (moe_decode._SharedFused.make)."""
import importlib
import types

import pytest
import torch

ops = importlib.import_module("vllm_plugin.exl3rocm.ops")


class FakeExt:
    def __init__(self, take=True):
        self.calls = []
        self.take = take

    def __getattr__(self, name):
        raise AttributeError(name)

    def exl3_gemv_groups_supported(self, k, widths, K, mcg, mul1):
        self.calls.append(("supported", k, tuple(widths), K))
        return self.take

    def exl3_gemv_groups(self, x, B, suh, svh, C, K, mcg, mul1, counters):
        self.calls.append(("groups", len(B), C.shape[-1], K, counters.numel()))
        C.fill_(3.0)
        return True

    def exl3_gemm(self, x, trellis, y, suh, xh, svh, *a):
        self.calls.append(("gemm", y.shape[-1]))
        y.fill_(2.0)


class OldExt(FakeExt):
    """An extension built without patch 0010."""

    def __getattribute__(self, name):
        if name.startswith("exl3_gemv_groups"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)


def tensors(k=256, n=384, K=6):
    return (torch.zeros(k // 16, n // 16, 16 * K, dtype=torch.int16), torch.ones(k, dtype=torch.float16),
            torch.ones(n, dtype=torch.float16))


@pytest.fixture
def fake(monkeypatch):
    def use(e):
        monkeypatch.setattr(ops, "_ext", e)
        monkeypatch.setattr(ops, "_GG_ON", True)
        monkeypatch.setattr(ops, "_gg_ok", {})
        ops._mr_counters.clear()
        return e
    return use


def module(widths, K=None):
    ts = [tensors(n=w) for w in widths]
    return [t[0] for t in ts], [t[1] for t in ts], [t[2] for t in ts], K or [6] * len(widths)


def test_one_token_mixed_widths_take_one_launch(fake):
    e = fake(FakeExt())
    tr, su, sv, K = module([384, 128])
    x = torch.randn(1, 256, dtype=torch.float16)
    y = ops.exl3_linear_groups(x, tr, su, sv, K, True, False)
    assert e.calls == [("supported", 256, (384, 128), 6), ("groups", 2, 512, 6, 4 * 4096)]
    assert y.shape == (1, 512) and bool((y == 3).all())
    # the support answer is cached per shape: the next call launches only
    e.calls.clear()
    ops.exl3_linear_groups(x, tr, su, sv, K, True, False)
    assert e.calls == [("groups", 2, 512, 6, 4 * 4096)]


def test_declined_old_extension_and_switch_off_keep_one_gemm_per_group(fake, monkeypatch):
    tr, su, sv, K = module([384, 128])
    x = torch.randn(1, 256, dtype=torch.float16)
    for e in (FakeExt(take=False), OldExt()):
        fake(e)
        y = ops.exl3_linear_groups(x, tr, su, sv, K, True, False)
        assert [c for c in e.calls if c[0] != "supported"] == [("gemm", 384), ("gemm", 128)]
        assert bool((y == 2).all())
    e = fake(FakeExt())
    monkeypatch.setattr(ops, "_GG_ON", False)
    ops.exl3_linear_groups(x, tr, su, sv, K, True, False)
    assert e.calls == [("gemm", 384), ("gemm", 128)]


def test_mixed_bits_and_more_rows_skip_it(fake):
    e = fake(FakeExt())
    tr, su, sv, _ = module([384, 128])
    ops.exl3_linear_groups(torch.randn(1, 256, dtype=torch.float16), tr, su, sv, [6, 5], True, False)
    assert e.calls == [("gemm", 384), ("gemm", 128)]


# ---------------------------------------------------------------------------------------------------------------
md = importlib.import_module("vllm_plugin.exl3rocm.moe_decode")


class FakeMoeExt:
    def __init__(self, has=True, take=True):
        self.has, self.take, self.asked = has, take, []

    def __getattr__(self, name):
        if name == "exl3_moe_shared_mgemv" and self.has:
            return lambda *a: True
        raise AttributeError(name)

    def exl3_moe_shared_mgemv_supported(self, k, n, K_r, K_s, mcg, mul1):
        self.asked.append((k, n, K_r, K_s))
        return self.take


class SiluAndMul:
    pass


def block(H=256, I=128, act=SiluAndMul, mcg=True):
    gu = types.SimpleNamespace(exl3_mgemm_ptrs=[torch.zeros(2, dtype=torch.int64)] * 3, exl3_n=[I, I], exl3_K=[6, 6],
                               exl3_is_mcg=mcg, exl3_is_mul1=not mcg)
    dn = types.SimpleNamespace(exl3_n=[H], exl3_K=[6], exl3_is_mcg=mcg, exl3_is_mul1=not mcg,
                               exl3_trellis_0=torch.zeros(I // 16, H // 16, 96, dtype=torch.int16),
                               exl3_suh_0=torch.ones(I, dtype=torch.float16), exl3_svh_0=torch.ones(H, dtype=torch.float16))
    se = types.SimpleNamespace(gate_up_proj=gu, down_proj=dn, act_fn=act())
    ex = types.SimpleNamespace(H=H, I=I, top_k=8, gu_fusable=True, cb_gate=(True, False), cb_up=(True, False),
                               cb_down=(True, False), K_gate=2, K_down=3)
    return types.SimpleNamespace(shared_expert=se), ex


@pytest.fixture
def moe_ext(monkeypatch):
    def use(e):
        monkeypatch.setattr(ops, "_ext", e)
        md._sf_buffers.clear()
        return e
    return use


def test_shared_fused_takes_a_matching_block(moe_ext):
    e = moe_ext(FakeMoeExt())
    b, ex = block()
    sf = md._SharedFused.make(b, ex)
    assert sf is not None and e.asked == [(256, 128, 2, 6), (128, 256, 3, 6)]
    assert sf.counters.numel() == 4096 and not bool(sf.counters.any())
    assert [int(t[0]) for t in sf.dn_ptrs] == [b.shared_expert.down_proj.exl3_trellis_0.data_ptr(),
                                               b.shared_expert.down_proj.exl3_suh_0.data_ptr(),
                                               b.shared_expert.down_proj.exl3_svh_0.data_ptr()]


@pytest.mark.parametrize("case", ["no_kernel", "declined", "env_off", "other_act", "mul1", "width"])
def test_shared_fused_declines(moe_ext, monkeypatch, case):
    moe_ext(FakeMoeExt(has=case != "no_kernel", take=case != "declined"))
    if case == "env_off":
        monkeypatch.setenv(md.SHARED_ENV, "0")
    b, ex = block(act=type("GeluAndMul", (), {}) if case == "other_act" else SiluAndMul, mcg=case != "mul1")
    if case == "width":
        b.shared_expert.gate_up_proj.exl3_n = [256, 256]
    assert md._SharedFused.make(b, ex) is None
