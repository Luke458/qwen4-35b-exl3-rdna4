"""CPU unit tests for VRAM-efficiency hooks (vram_opt, topk_topp_rdna4, ops RECON_SLICE_N, vision_stream)."""
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_plugin.exl3rocm import ops, topk_topp_rdna4, vision_stream, vram_opt


def test_recon_slice_n_defaults_to_8192():
    assert ops.RECON_SLICE_N == 8192
    assert ops._TORCH_HGEMM is True


def test_shared_capture_stream_reuses_one_stream_across_captures(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.distributed import parallel_state as ps

    seen_streams = []

    @contextmanager
    def fake_graph_capture(device, stream=None):
        seen_streams.append(stream)
        yield NS(stream=stream)

    fake_stream_objs = []

    def fake_shared(device):
        if not fake_stream_objs:
            fake_stream_objs.append(object())
        return fake_stream_objs[0]

    monkeypatch.setattr(ps, "graph_capture", fake_graph_capture)
    monkeypatch.setattr(vram_opt, "_shared_capture_stream", fake_shared)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv(vram_opt.SHARED_STREAM_ENV, raising=False)

    assert vram_opt._install_shared_capture_stream() is True
    with ps.graph_capture(torch.device("cuda:0")) as c1:
        pass
    with ps.graph_capture(torch.device("cuda:0")) as c2:
        pass
    explicit = object()
    with ps.graph_capture(torch.device("cuda:0"), stream=explicit) as c3:
        pass

    assert seen_streams[0] is fake_stream_objs[0]
    assert seen_streams[1] is fake_stream_objs[0]
    assert seen_streams[2] is explicit
    assert c1.stream is c2.stream and c3.stream is explicit


def test_topk_topp_rdna4_cpu_fallback_matches_pytorch():
    pytest.importorskip("vllm")
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    torch.manual_seed(0)
    logits = torch.randn(3, 64, dtype=torch.float32)
    k = torch.tensor([10, 64, 5], dtype=torch.int32)
    p = torch.tensor([0.9, 0.8, 1.0], dtype=torch.float32)
    ref = apply_top_k_top_p_pytorch(logits.clone(), k, p, allow_cpu_sync=True)
    got = topk_topp_rdna4.apply_top_k_top_p_rdna4(logits.clone(), k, p)
    assert torch.equal(got, ref)


def test_sort_nonneg_i32_triton_cpu_fallback():
    x = torch.tensor([5, 0, 3, 5, 1, 0], dtype=torch.int32)
    vals, perm = topk_topp_rdna4.sort_nonneg_i32_triton(x)
    assert vals.tolist() == [0, 0, 1, 3, 5, 5]
    assert x[perm].tolist() == vals.tolist()


def test_vision_stream_quantized_check():
    assert vision_stream._quantized_vision(NS(modules={"visual.blocks.0.attn.qkv": 4})) is True
    assert vision_stream._quantized_vision(NS(modules={"language_model.model.layers.0.mlp": 3})) is False
    assert vision_stream._quantized_vision(None) is False
