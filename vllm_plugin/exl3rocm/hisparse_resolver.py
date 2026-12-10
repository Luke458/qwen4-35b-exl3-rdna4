"""L2-scratch HiSparse residency resolver for RDNA4 (lifts the 64 KiB LDS cap on speculative tokens).

vLLM's stock `hisparse_resolve_residency_kernel` keeps the union hash table (2 * int32 * hash_size) and
compacted LRU array (int16 * hot_size) in per-block shared memory (LDS). On 64 KiB LDS GPUs (RDNA4 /
gfx1201), Qwen4 QSA (`top_k = 2051`) fits at most 3 query rows (MTP-2, `device_buffer_size <= 6153`,
63,882 B LDS with a 99.98%-full hash table), blocking MTP-3 (4 rows) and DFlash2 N=5/N=7 (6-8 rows).

This module JIT-builds `exl3_hisparse::resolve_residency` (`csrc/hisparse_resolver/resolver.hip`), which
keeps the exact deterministic 5-phase algorithm while placing `hash_keys`, `hash_vals`, and `lru_out` in a
tiny per-state-row L2-resident GPU scratch buffer (< 0.5 MiB total, shared across QSA layers, allocated
before graph capture) with a full 4x-sparse hash table. LDS drops to `4 * (3 * cdiv(hot_size, 32) + 7)` B
(2.3 KiB @ 6,153 rows, 3.8 KiB @ 10,255 rows, 5.3 KiB @ 14,357 rows, 12.0 KiB @ max 32,768 rows).

Set `EXL3_HISPARSE_L2_RESOLVER=0` to revert to vLLM's stock LDS kernel.

Build once per torch version (JIT, cached under ~/.cache/exl3rocm/hisparse_resolver):
    python -m vllm_plugin.exl3rocm.hisparse_resolver
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger("vllm.exl3rocm")

ENV = "EXL3_HISPARSE_L2_RESOLVER"
HASH_LOAD_INVERSE = 4
HERE = Path(__file__).resolve().parent / "csrc" / "hisparse_resolver"

_LOADED: dict[str, bool] = {}
_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def lds_bytes(hot_size: int) -> int:
    """LDS bytes required by the L2-scratch resolver for a given `device_buffer_size`."""
    num_chunks = (int(hot_size) + 31) // 32
    return 4 * (3 * num_chunks + 7)


def hash_width(max_union_rows: int) -> int:
    """4x-sparse open-addressing table width (load factor <= 25%)."""
    return HASH_LOAD_INVERSE * int(max_union_rows) + 1


def _build_dir() -> Path:
    h = hashlib.sha256()
    h.update((HERE / "resolver.hip").read_bytes())
    h.update(Path(__file__).read_bytes())
    h.update(torch.__version__.encode())
    root = Path(
        os.environ.get(
            "EXL3_HISPARSE_RESOLVER_BUILD",
            Path.home() / ".cache" / "exl3rocm" / "hisparse_resolver",
        )
    )
    return root / h.hexdigest()[:16]


def load(verbose: bool = False) -> bool:
    """Build (if needed) and load `torch.ops.exl3_hisparse.resolve_residency`."""
    if "ok" in _LOADED:
        return _LOADED["ok"]
    _LOADED["ok"] = False
    if not torch.version.hip:
        return False
    out = _build_dir()
    lib = out / "exl3_hisparse_resolver.so"
    if not lib.exists():
        from torch.utils import cpp_extension

        src_dir = out / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        src_dst = src_dir / "resolver.hip"
        src_text = (HERE / "resolver.hip").read_text()
        if not src_dst.exists() or src_dst.read_text() != src_text:
            src_dst.write_text(src_text)
        arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201")
        cpp_extension.load(
            name="exl3_hisparse_resolver",
            sources=[str(src_dst)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                f"--offload-arch={arch}",
                "-fno-gpu-rdc",
            ],
            build_directory=str(out),
            with_cuda=True,
            is_python_module=False,
            is_standalone=False,
            keep_intermediates=False,
            verbose=verbose,
        )
        if not lib.exists():
            raise RuntimeError(f"hisparse_resolver: build produced no {lib}")
    else:
        torch.ops.load_library(str(lib))
    _LOADED["ok"] = hasattr(torch.ops.exl3_hisparse, "resolve_residency")
    return _LOADED["ok"]


def get_scratch(
    device: torch.device,
    num_state_rows: int,
    max_union_rows: int,
    hot_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a shared, fixed-address L2 scratch tuple `(hash_keys, hash_vals, lru_out)`.

    All QSA layers on the same device share one scratch allocation (layers resolve sequentially on one
    stream), allocated eagerly at HiSparse cache binding time so captured CUDA/HIP graphs never allocate.
    """
    dev = torch.device(device)
    rows = max(1, int(num_state_rows))
    h_width = hash_width(max_union_rows)
    h_size = int(hot_size)
    key = (dev,)
    cur = _SCRATCH.get(key)
    if (
        cur is not None
        and cur[0].shape[0] >= rows
        and cur[0].shape[1] >= h_width
        and cur[2].shape[1] >= h_size
    ):
        return cur
    if cur is not None:
        rows = max(rows, cur[0].shape[0])
        h_width = max(h_width, cur[0].shape[1])
        h_size = max(h_size, cur[2].shape[1])
    keys = torch.empty((rows, h_width), dtype=torch.int32, device=dev)
    vals = torch.empty((rows, h_width), dtype=torch.int32, device=dev)
    lru_out = torch.empty((rows, h_size), dtype=torch.int16, device=dev)
    _SCRATCH[key] = (keys, vals, lru_out)
    nbytes = (keys.numel() + vals.numel()) * 4 + lru_out.numel() * 2
    logger.info(
        "exl3rocm: HiSparse L2 residency scratch %.0f KiB (%d req x [hash=%d, hot=%d], LDS=%d B)",
        nbytes / 1024,
        rows,
        h_width,
        h_size,
        lds_bytes(h_size),
    )
    return _SCRATCH[key]


class _CacheOpsProxy:
    """Delegates all HiSparse cache ops to `_C_cache_ops` except `hisparse_resolve_residency`."""

    def __init__(self, inner, scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        self._inner = inner
        self._scratch = scratch

    def hisparse_resolve_residency(self, *args):
        return torch.ops.exl3_hisparse.resolve_residency(*args, *self._scratch)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def install() -> bool:
    """Install the L2-scratch HiSparse residency resolver on ROCm unless disabled via env."""
    if os.environ.get(ENV, "1") == "0":
        return False
    if not torch.version.hip:
        return False
    try:
        from vllm.v1.hisparse import backend as hs_be
        from vllm.v1.hisparse import runtime as hs_rt
    except Exception as e:  # noqa: BLE001
        logger.debug("exl3rocm: %s: vllm.v1.hisparse unavailable (%s)", ENV, e)
        return False

    if getattr(hs_rt._check_residency_shared_memory, "_exl3_l2_resolver", False):
        return True

    orig_check = hs_rt._check_residency_shared_memory
    orig_create = hs_be.CUDAHiSparseBackend.create_cache_ops

    def _check_residency_shared_memory(device: torch.device, config) -> None:
        if os.environ.get(ENV, "1") == "0":
            return orig_check(device, config)
        try:
            ok = load()
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "exl3rocm: HiSparse L2 resolver build failed (%s); falling back to stock LDS resolver",
                e,
            )
            ok = False
        if not ok:
            return orig_check(device, config)
        hot_size = config.device_buffer_size
        required = lds_bytes(hot_size)
        device_index = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        available = hs_rt.get_max_shared_memory_bytes(device_index)
        if required > available:
            raise ValueError(
                f"HiSparse L2 residency resolver needs {required} B of LDS for "
                f"device_buffer_size={hot_size}, but the device allows {available} B."
            )

    def create_cache_ops(self, runtime):
        inner = orig_create(self, runtime)
        if os.environ.get(ENV, "1") == "0" or runtime.device.type != "cuda":
            return inner
        try:
            ok = load()
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "exl3rocm: HiSparse L2 resolver unavailable (%s); using stock LDS resolver",
                e,
            )
            ok = False
        if not ok:
            return inner
        scratch = get_scratch(
            runtime.device,
            runtime.max_num_reqs,
            runtime.max_union_rows,
            runtime.region_stride,
        )
        return _CacheOpsProxy(inner, scratch)

    _check_residency_shared_memory._exl3_l2_resolver = True
    create_cache_ops._exl3_l2_resolver = True
    hs_rt._check_residency_shared_memory = _check_residency_shared_memory
    hs_be.CUDAHiSparseBackend.create_cache_ops = create_cache_ops
    return True


if __name__ == "__main__":
    print(
        "exl3_hisparse.resolve_residency available:",
        load(verbose=True),
        "build dir:",
        _build_dir(),
    )
