"""W8A16 group-128 symmetric INT8 linear kernel (single-kernel Triton WMMA + fused Split-K)
for dense draft models (DFlash2) and Qwen4 hyper-connection down-projections.

Used by:
  - ``dflash.py`` (``EXL3_DFLASH_INT8=1``): quantizes DFlash2's 33 dense FP16 linears
    (521 -> 265 MiB, freeing ~256 MiB VRAM and speeding up drafter GEMMs ~3.8x on gfx1201).
  - ``hc_decode.py`` (``EXL3_HC_DOWN_INT8=1``): quantizes dense FP16 ``hc_down`` [272, 8192]
    when ``EXL3_HC_EXL3=0`` (~361 -> 183 MiB, freeing ~178 MiB VRAM and running in ~8.2 us
    across M=1..8 vs ~36.6 us in vLLM's ``swmmac_gemm`` at M=5..6).

Storage format per [N, K] weight (K % 128 == 0):
  - ``wq``:   int8  [N, K] contiguous (row-major)
  - ``sc_t``: fp16  [K // 128, N] contiguous (group-major so loads along N are coalesced)
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

GROUP_SIZE = 128

_k = None
_splitk_ws: dict[torch.device, torch.Tensor] = {}
_splitk_ctr: dict[torch.device, torch.Tensor] = {}


def quantize_w8a16_g128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 int8 quantization of [N, K] fp16/bf16 weight -> (wq [N, K], sc_t [K//128, N])."""
    n, k = w.shape
    if k % GROUP_SIZE != 0:
        raise ValueError(f"w8a16_g128 requires K divisible by {GROUP_SIZE}, got {k}")
    wf = w.float().reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    sc = (wf.abs().amax(dim=2) / 127.0).clamp_min(1e-8)
    wq = torch.round(wf / sc[:, :, None]).clamp(-127, 127).to(torch.int8).reshape(n, k).contiguous()
    sc_t = sc.to(torch.float16).transpose(0, 1).contiguous()
    return wq, sc_t


def reserve_splitk_ws(device: torch.device | str, numel: int, max_tiles: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure the per-device Split-K fp32 workspace and int32 completion counters are allocated (call at load time)."""
    dev = torch.device(device)
    buf = _splitk_ws.get(dev)
    if buf is None or buf.numel() < numel:
        _splitk_ws[dev] = torch.empty(numel, dtype=torch.float32, device=dev)
    ctr = _splitk_ctr.get(dev)
    if ctr is None or ctr.numel() < max_tiles:
        _splitk_ctr[dev] = torch.zeros(max_tiles, dtype=torch.int32, device=dev)
    return _splitk_ws[dev], _splitk_ctr[dev]


def _kernels():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["M", "stride_xm", "stride_ym"])
        def w8a16_wmma_g128_kernel(
            x_ptr, wq_ptr, sc_ptr, bias_ptr, ws_ptr, ctr_ptr, y_ptr,
            M, N, K,
            stride_xm, stride_ym,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
            SPLIT_K: tl.constexpr,
            HAS_BIAS: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            pid_k = tl.program_id(2)
            num_pid_n = tl.num_programs(1)

            m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = m_offs < M
            n_mask = n_offs < N

            k_per_split = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
            k_start = pid_k * k_per_split
            k_end = tl.minimum(k_start + k_per_split, K)

            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            k_offs0 = tl.arange(0, BLOCK_K)

            for k in range(k_start, k_end, BLOCK_K):
                ko = k + k_offs0
                km = ko < K
                a = tl.load(
                    x_ptr + m_offs[:, None] * stride_xm + ko[None, :],
                    mask=m_mask[:, None] & km[None, :],
                    other=0.0,
                )
                w = tl.load(
                    wq_ptr + n_offs[:, None] * K + ko[None, :],
                    mask=n_mask[:, None] & km[None, :],
                    other=0,
                ).to(tl.float16)
                g = k // 128
                sc = tl.load(sc_ptr + g * N + n_offs, mask=n_mask, other=0.0)
                w = w * sc[:, None]
                acc = tl.dot(a, tl.trans(w), acc)

            if SPLIT_K == 1:
                if HAS_BIAS:
                    b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
                    acc = acc + b[None, :]
                tl.store(
                    y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :],
                    acc.to(tl.float16),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
            else:
                # Single-kernel Split-K epilogue: every split writes its partial to ws_ptr with
                # global cache bypass (.cg), synchronizes the CTA, then atomically increments the
                # tile completion counter; the last split reduces all partials and resets the counter.
                tile_id = pid_m * num_pid_n + pid_n
                tl.store(
                    ws_ptr + (pid_k * M + m_offs[:, None]) * N + n_offs[None, :],
                    acc,
                    mask=m_mask[:, None] & n_mask[None, :],
                    cache_modifier=".cg",
                )
                tl.debug_barrier()
                arrived = tl.atomic_add(ctr_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
                if arrived == SPLIT_K - 1:
                    total = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                    for sk in tl.static_range(SPLIT_K):
                        total += tl.load(
                            ws_ptr + (sk * M + m_offs[:, None]) * N + n_offs[None, :],
                            mask=m_mask[:, None] & n_mask[None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        )
                    if HAS_BIAS:
                        b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
                        total = total + b[None, :]
                    tl.store(
                        y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :],
                        total.to(tl.float16),
                        mask=m_mask[:, None] & n_mask[None, :],
                    )
                    tl.atomic_xchg(ctr_ptr + tile_id, 0, sem="release", scope="gpu")

        @triton.jit
        def w8a16_rows_kernel(
            x_ptr, wq_ptr, sc_ptr, bias_ptr, y_ptr,
            N, stride_xm, stride_ym,
            M: tl.constexpr,
            K: tl.constexpr,
            ROWS: tl.constexpr,
            HAS_BIAS: tl.constexpr,
        ):
            # Few-row GEMV: each program owns ROWS output columns over the whole K for all M rows, so the weight
            # streams once with no Split-K workspace, counters or second pass. Each 128-group's partial dot is
            # scaled once (fp32), instead of rounding every dequantized weight to fp16.
            G: tl.constexpr = K // 128
            g = tl.arange(0, G)
            kk = g[:, None] * 128 + tl.arange(0, 128)[None, :]
            n0 = tl.program_id(0) * ROWS
            for r in tl.static_range(ROWS):
                n = n0 + r
                if n < N:
                    w = tl.load(wq_ptr + n.to(tl.int64) * K + kk).to(tl.float32)
                    sc = tl.load(sc_ptr + g * N + n).to(tl.float32)
                    for m in tl.static_range(M):
                        xv = tl.load(x_ptr + m * stride_xm + kk).to(tl.float32)
                        acc = tl.sum(tl.sum(w * xv, axis=1) * sc, axis=0)
                        if HAS_BIAS:
                            acc += tl.load(bias_ptr + n).to(tl.float32)
                        tl.store(y_ptr + m * stride_ym + n, acc.to(tl.float16))

        _k = (triton, w8a16_wmma_g128_kernel, w8a16_rows_kernel)
    return _k


# EXL3_W8A16_ROWS=1 (default): M <= ROWS_MAX_M with K <= 8192 and N <= 512 (the Qwen4 hyper-connection down
# projection [272, 8192], 80 calls per decode step) runs w8a16_rows_kernel instead of the WMMA Split-K kernel.
# gfx1201, weights DRAM-cold, warmed-up graph replays (bench_hc_down.py, 2026-12-09), us per call, WMMA -> rows
# (1 row, 8 warps): M=1 8.02 -> 6.35, M=2 ~8.1 -> 6.98, M=3 8.15 -> 7.57, M=4 8.17 vs 8.23, M=6 8.19 vs 9.57.
ROWS_ENV = "EXL3_W8A16_ROWS"
ROWS_MAX_M = 3
ROWS_CFG = (int(os.environ.get("EXL3_W8A16_ROWS_PER_PROG", "1")), int(os.environ.get("EXL3_W8A16_ROWS_WARPS", "8")))


def _use_rows(m: int, n: int, k: int) -> bool:
    return (os.environ.get(ROWS_ENV, "1") != "0" and 1 <= m <= ROWS_MAX_M and n <= 512 and k <= 8192
            and k % GROUP_SIZE == 0 and (k // GROUP_SIZE) & (k // GROUP_SIZE - 1) == 0)


def _pick_config(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps) tuned for gfx1201 DFlash2 & HC shapes."""
    if m <= 16:
        if n <= 512 and k >= 4096:
            return 16, 32, 64, 16, 2
        if n <= 1024:
            sk = 8 if k >= 1024 else 4 if k >= 512 else 1
            return 16, 32, 128, sk, 2
        if n <= 4096 and k >= 4096:
            return 16, 32, 64, 4, 2
        if n <= 4096:
            sk = 4 if k >= 512 else 1
            return 16, 64, 64, sk, 4
        sk = 4 if k >= 512 else 1
        return 16, 64, 128, sk, 4
    if m <= 64:
        return 32, 64, 64, 1, 4
    return 64, 128, 64, 1, 4


def _w8a16_g128_linear_impl(
    x: torch.Tensor,
    wq: torch.Tensor,
    sc_t: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n, k = wq.shape
    x2 = x.reshape(-1, k)
    if x2.dtype != torch.float16:
        x2 = x2.to(torch.float16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty((m, n), dtype=torch.float16, device=x.device)
    if m == 0:
        return y.view(*x.shape[:-1], n)
    if not x2.is_cuda:
        sc = sc_t.transpose(0, 1).float().unsqueeze(2)
        deq = (wq.reshape(n, k // GROUP_SIZE, GROUP_SIZE).float() * sc).reshape(n, k).to(torch.float16)
        out = F.linear(x2, deq, bias.to(torch.float16) if bias is not None else None)
        return out.view(*x.shape[:-1], n)

    triton, wmma_k, rows_k = _kernels()
    has_bias = bias is not None
    b_ptr = bias.contiguous() if has_bias else y
    if _use_rows(m, n, k):
        rows, nw = ROWS_CFG
        rows_k[(triton.cdiv(n, rows),)](
            x2, wq, sc_t, b_ptr, y, n, x2.stride(0), y.stride(0),
            M=m, K=k, ROWS=rows, HAS_BIAS=has_bias, num_warps=nw,
        )
        return y.view(*x.shape[:-1], n)
    bm, bn, bk, sk, nw = _pick_config(m, n, k)
    n_tiles_m = triton.cdiv(m, bm)
    n_tiles_n = triton.cdiv(n, bn)
    if sk > 1:
        ws, ctr = reserve_splitk_ws(x.device, sk * m * n, max(4096, n_tiles_m * n_tiles_n))
    else:
        ws, ctr = reserve_splitk_ws(x.device, 1, 1)
    grid = (n_tiles_m, n_tiles_n, sk)
    wmma_k[grid](
        x2, wq, sc_t, b_ptr, ws, ctr, y,
        m, n, k,
        x2.stride(0), y.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, HAS_BIAS=has_bias,
        num_warps=nw,
    )
    return y.view(*x.shape[:-1], n)


if not hasattr(torch.ops.exl3rocm, "w8a16_g128_linear"):
    @torch.library.custom_op("exl3rocm::w8a16_g128_linear", mutates_args=())
    def w8a16_g128_linear(
        x: torch.Tensor,
        wq: torch.Tensor,
        sc_t: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _w8a16_g128_linear_impl(x, wq, sc_t, bias)

    @w8a16_g128_linear.register_fake
    def _(x, wq, sc_t, bias=None):
        return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.float16)
else:
    w8a16_g128_linear = torch.ops.exl3rocm.w8a16_g128_linear


class W8A16G128LinearMethod:
    """Drop-in post-load LinearMethod for dense layers quantized to group-128 int8."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.ops.exl3rocm.w8a16_g128_linear(x, layer.exl3_wq, layer.exl3_sc_t, bias)
