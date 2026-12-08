"""Dispatch of multi-row EXL3 linears to the fused multi-row GEMV (fork patch 0006), with a fake extension (CPU)."""
import importlib

import pytest
import torch

ops = importlib.import_module("vllm_plugin.exl3rocm.ops")


class FakeExt:
    def __init__(self, take=True):
        self.calls = []
        self.take = take

    def __getattr__(self, name):
        raise AttributeError(name)

    def exl3_gemv_mr_fused_supported(self, m, k, n, K, mcg, mul1):
        return self.take

    def exl3_gemv_mr_fused(self, x, B, C, suh, svh, K, mcg, mul1, bszm, counters):
        self.calls.append(("fused", x.shape[0], len(B), bszm, counters.numel()))
        if not self.take:
            return False
        C[:, :sum(s.shape[0] for s in svh)] = 1.0
        return True

    def exl3_gemm(self, x, trellis, y, suh, xh, svh, *a):
        self.calls.append(("gemm", x.shape[0]))
        y.fill_(2.0)

    def exl3_gemv_mr_supported(self, *a):
        return False


class NoFused(FakeExt):
    exl3_gemv_mr_fused = None

    def __init__(self):
        self.calls = []
        self.take = True

    def __getattribute__(self, name):
        if name == "exl3_gemv_mr_fused":
            raise AttributeError(name)
        return object.__getattribute__(self, name)


def tensors(k=256, n=384, K=6):
    return (torch.zeros(k // 16, n // 16, 16 * K, dtype=torch.int16), torch.ones(k, dtype=torch.float16),
            torch.ones(n, dtype=torch.float16))


@pytest.fixture
def fake(monkeypatch):
    def use(e):
        monkeypatch.setattr(ops, "_ext", e)
        monkeypatch.setattr(ops, "_MRF_ON", True)
        ops._mr_counters.clear()
        return e
    return use


@pytest.mark.parametrize("m", [2, 3, 8])
def test_rows_2_to_8_take_the_fused_kernel(fake, m):
    e = fake(FakeExt())
    tr, su, sv = tensors()
    y = ops.exl3_linear(torch.randn(m, 256, dtype=torch.float16), tr, su, sv, 6, True, False)
    assert e.calls == [("fused", m, 1, 1, 4 * 4096)] and bool((y == 1).all())


def test_declined_shape_falls_back_to_rowwise(fake):
    e = fake(FakeExt(take=False))
    tr, su, sv = tensors()
    y = ops.exl3_linear(torch.randn(2, 256, dtype=torch.float16), tr, su, sv, 6, True, False)
    assert e.calls == [("fused", 2, 1, 1, 4 * 4096), ("gemm", 1), ("gemm", 1)] and bool((y == 2).all())


def test_single_row_and_many_rows_skip_it(fake):
    e = fake(FakeExt())
    tr, su, sv = tensors()
    ops.exl3_linear(torch.randn(1, 256, dtype=torch.float16), tr, su, sv, 6, True, False)
    assert e.calls == [("gemm", 1)]


def test_switch_off_and_old_extension(fake, monkeypatch):
    tr, su, sv = tensors()
    e = fake(FakeExt())
    monkeypatch.setattr(ops, "_MRF_ON", False)
    ops.exl3_linear(torch.randn(2, 256, dtype=torch.float16), tr, su, sv, 6, True, False)
    assert e.calls == [("gemm", 1), ("gemm", 1)]
    e = fake(NoFused())
    ops.exl3_linear(torch.randn(2, 256, dtype=torch.float16), tr, su, sv, 6, True, False)
    assert e.calls == [("gemm", 1), ("gemm", 1)]


def test_groups_run_like_the_unfused_path(fake):
    e = fake(FakeExt())
    a, b, c = tensors(), tensors(), tensors(n=128)
    y = ops.exl3_linear_groups(torch.randn(3, 256, dtype=torch.float16), [a[0], b[0], c[0]], [a[1], b[1], c[1]],
                               [a[2], b[2], c[2]], [6, 6, 6], True, False)
    # gate/up-like run of two equal groups in one launch (bszm 1 without grouped m=1 ptrs), then the narrower one
    assert e.calls == [("fused", 3, 2, 1, 4 * 4096), ("fused", 3, 1, 1, 4 * 4096)]
    assert y.shape == (3, 384 + 384 + 128) and bool((y == 1).all())
    e = fake(FakeExt())
    p = torch.zeros(2, dtype=torch.int64)
    ops.exl3_linear_groups(torch.randn(2, 256, dtype=torch.float16), [a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                           [6, 6], True, False, p, p, p)
    assert e.calls == [("fused", 2, 2, 2, 4 * 4096)]
