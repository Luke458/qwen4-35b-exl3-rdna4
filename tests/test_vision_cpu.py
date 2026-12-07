"""CPU-only checks for vllm_plugin/exl3rocm/vision_cpu.py (EXL3_VISION_CPU). Needs torch and vLLM (.venv-vllm)."""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
vision_cpu = pytest.importorskip("exl3rocm.vision_cpu")


def _reference(q, k, v, lens, scale):
    """Dense attention with a block-diagonal mask: tokens attend only within their own image."""
    s = q.shape[1]
    seg = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens))
    mask = seg[:, None] == seg[None, :]
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))  # b h s d
    w = (qh @ kh.transpose(-1, -2)) * scale
    w = w.masked_fill(~mask, float("-inf")).softmax(-1)
    assert w.shape[-1] == s
    return (w @ vh).transpose(1, 2)


@pytest.mark.parametrize("lens", [[37], [16, 9, 30]])
def test_sdpa_varlen_matches_block_diagonal_attention(lens):
    g = torch.Generator().manual_seed(0)
    s, h, d = sum(lens), 4, 72
    q, k, v = (torch.randn(1, s, h, d, generator=g) for _ in range(3))
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    cu_padded = torch.cat([cu, cu[-1:].repeat(2)])  # cu_seqlens padded to a batch size repeat the last offset
    scale = 1 / math.sqrt(d)
    ref = _reference(q, k, v, lens, scale)
    for c in (cu, cu_padded):
        out = vision_cpu.sdpa_varlen(q, k, v, c, scale)
        assert out.shape == (1, s, h, d)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("EXL3_VISION_CPU", raising=False)
    assert not vision_cpu.enabled()
    monkeypatch.setenv("EXL3_VISION_CPU", "1")
    assert vision_cpu.enabled()


def test_threads_and_dtype(monkeypatch):
    monkeypatch.setenv("EXL3_VISION_CPU_THREADS", "3")
    assert vision_cpu.num_threads() == 3
    monkeypatch.delenv("EXL3_VISION_CPU_THREADS")
    assert vision_cpu.num_threads() >= 1
    monkeypatch.delenv("EXL3_VISION_CPU_DTYPE", raising=False)
    assert vision_cpu.compute_dtype() is torch.float32
    monkeypatch.setenv("EXL3_VISION_CPU_DTYPE", "bf16")
    assert vision_cpu.compute_dtype() is torch.bfloat16
    monkeypatch.setenv("EXL3_VISION_CPU_DTYPE", "int8")
    with pytest.raises(ValueError):
        vision_cpu.compute_dtype()


def test_exl3_vision_checkpoints_stay_on_gpu():
    class Cfg:
        modules = {"layers.0.mlp.down_proj": (4, 2048, 512)}
    assert not vision_cpu._quantized_vision(Cfg())
    Cfg.modules["visual.blocks.0.mlp.linear_fc1"] = (4, 1152, 4352)
    assert vision_cpu._quantized_vision(Cfg())
    assert not vision_cpu._quantized_vision(None)
