"""CPU unit tests for the L2-scratch HiSparse residency resolver (hisparse_resolver.py).

GPU bit-exact parity against vLLM's stock LDS kernel and a Python reference for query_rows=1..8
lives in vllm_plugin/tools/check_hisparse_resolver.py.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_plugin.exl3rocm import hisparse_resolver as hr


def test_lds_budget_stays_far_below_rdna4_64k():
    # MTP-2 (6,153), MTP-3 (10,255), DFlash2 N=5 (14,357), DFlash2 N=7 (18,459), int16 max (32,768)
    assert hr.lds_bytes(6153) == 2344
    assert hr.lds_bytes(10255) == 3880
    assert hr.lds_bytes(14357) == 5416
    assert hr.lds_bytes(18459) == 6952
    assert hr.lds_bytes(32768) == 12316
    assert hr.lds_bytes(32768) < 65536


def test_hash_width_is_4x_sparse():
    assert hr.hash_width(6153) == 4 * 6153 + 1
    assert hr.hash_width(8204) == 4 * 8204 + 1
    assert hr.hash_width(12306) == 4 * 12306 + 1


def test_check_residency_shared_memory_hook_and_kill_switch(monkeypatch):
    from vllm.v1.hisparse import runtime as hs_rt

    # Reset install marker if previously installed in the same process.
    monkeypatch.setattr(hr, "load", lambda verbose=False: True)
    monkeypatch.setattr(torch.version, "hip", torch.version.hip or "7.2-test")
    monkeypatch.setattr(hs_rt, "get_max_shared_memory_bytes", lambda _idx: 65536)

    assert hr.install() is True

    # MTP-3 (4 query rows * 2051 = 8204 union, 10255 hot) & DFlash2 N=5 (6 * 2051 = 12306, 14357 hot)
    cfg_mtp3 = NS(device_buffer_size=10255, max_union_rows=8204)
    cfg_dflash5 = NS(device_buffer_size=14357, max_union_rows=12306)
    cfg_dflash7 = NS(device_buffer_size=18459, max_union_rows=16408)

    monkeypatch.setenv(hr.ENV, "1")
    hs_rt._check_residency_shared_memory(torch.device("cuda:0"), cfg_mtp3)
    hs_rt._check_residency_shared_memory(torch.device("cuda:0"), cfg_dflash5)
    hs_rt._check_residency_shared_memory(torch.device("cuda:0"), cfg_dflash7)

    # Kill switch restores stock 64 KiB LDS rejection on MTP-3+.
    monkeypatch.setenv(hr.ENV, "0")
    with pytest.raises(ValueError, match="shared memory per block"):
        hs_rt._check_residency_shared_memory(torch.device("cuda:0"), cfg_mtp3)


def test_cache_ops_proxy_forwards_and_appends_scratch(monkeypatch):
    calls = []

    class FakeInner:
        def hisparse_gather_compact(self, *args):
            calls.append(("gather_compact", args))
            return "ok"

    fake_scratch = (
        torch.empty((1, 10), dtype=torch.int32),
        torch.empty((1, 10), dtype=torch.int32),
        torch.empty((1, 4), dtype=torch.int16),
    )

    class FakeNs:
        def resolve_residency(self, *args):
            calls.append(("resolve_residency", args))

    monkeypatch.setattr(torch.ops, "exl3_hisparse", FakeNs(), raising=False)
    proxy = hr._CacheOpsProxy(FakeInner(), fake_scratch)

    assert proxy.hisparse_gather_compact(1, 2) == "ok"
    proxy.hisparse_resolve_residency("a", "b")
    assert calls[0] == ("gather_compact", (1, 2))
    assert calls[1][0] == "resolve_residency"
    assert calls[1][1][:2] == ("a", "b")
    assert calls[1][1][2:] == fake_scratch
