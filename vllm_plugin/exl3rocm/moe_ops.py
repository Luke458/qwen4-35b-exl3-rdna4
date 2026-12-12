"""
Routed-expert compute for an EXL3-quantized MoE layer, independent of vLLM.

Backs Exl3MoEMethod.apply(): given hidden states x [M, H] fp16 and the router's
topk_ids [M, k] int32 / topk_weights [M, k] fp32, return the weighted routed sum
[M, H] fp16 (router weights applied, no shared expert).

Each expert is three EXL3 tensors (gate [H -> I], up [H -> I], down [I -> H]),
stored here as per-expert stacked, contiguous tensors so a weight loader can copy
expert e into row e:

    {gate,up}_trellis  int16 [E, H/16, I/16, 16*K]     {gate,up}_suh fp16 [E, H]   {gate,up}_svh fp16 [E, I]
    down_trellis       int16 [E, I/16, H/16, 16*K]     down_suh      fp16 [E, I]   down_svh      fp16 [E, H]

One EXL3 tensor computes y = had(had(x * suh) @ W_inner) * svh (had = 128-wide
block Hadamard); the kernels do the transforms themselves, the codebook is a flag
(mcg / mul1; the checkpoint's `mcg` tensor holds the multiplier constant, which
the kernels hardcode), so nothing from the exllamav3 python package is needed.

Two paths, both built only from kernels the fork runs on gfx1201:

  small-M (any M, graph-safe, no host syncs, no scratch allocation):
      tokens in chunks of T (T*k slots <= 128, the multi-matrix GEMV's limit);
      per chunk: gather x per slot -> exl3_mgemm (m == 1 rows -> the plain-launch
      multi-matrix GEMV, exl3_mgemv_rdna.hip) for gate+up in ONE launch when
      2*T*k <= 128 (combined [gate | up] pointer table, indices [ids | ids + E]),
      else two -> silu_mul -> exl3_mgemm down (fp32 out, one row per slot) ->
      bmm with the fp32 router weights -> fp16 out.
  large-M (eager prefill only), taken when the stream is not capturing and M > fused_m_threshold (32) with the
  fused kernels, else M > large_m_threshold:
      fused (patch 0014, exl3_moe_prefill): exl3_moe_route sorts the assignments by expert on the device; one
      gate/up kernel and one down kernel decode the trellis in registers, multiply with WMMA, fuse the rotations
      and silu, and add the weighted rows into an int64 fixed-point accumulator (exact); scratch in ops._wbuf.
      expert groups (without it): one host sync for the per-expert counts, groups of experts (count-sorted,
      bounded padding) through reconstruct_batch (fp16 rotated-basis weights) + had_r_128_batch + torch.bmm,
      each group's weighted output added into the int64 fixed-point accumulator (EXL3_MOE_EXACT_COMBINE=0:
      index_add_ into fp32).

The fused exl3_moe kernel is not used: the fork steers gfx120x away from it
(rocm_py: fused_mode_buffers = None on gfx12), it is unvalidated on RDNA4, and its
non-cooperative grid relies on co-residency for its barriers.
"""
from __future__ import annotations

import os

import numpy as np
import torch

import exllamav3_ext as ext

# EXL3_MOE_HOST_SORT=0: sort the prefill expert assignments on the GPU (torch.argsort, the old path)
_HOST_SORT = os.environ.get("EXL3_MOE_HOST_SORT", "1") != "0"

# EXL3_MOE_FUSED_COMBINE=0: the old small-M epilogue (index copy + add, fp32 bmm for the weighted sum, copies)
_FUSED_COMBINE = os.environ.get("EXL3_MOE_FUSED_COMBINE", "1") != "0"

# EXL3_MOE_EXACT_COMBINE=0: prefill (large-M) adds each expert group's weighted output into an fp32 accumulator with
# index_add_, the old path (float atomics, ~2.3 ms per layer at 1,024 tokens on gfx1201, order-dependent). Default: one
# kernel per group adds w * d into an int64 2^-32 fixed-point accumulator (integer atomics, ~20x faster, exact sum
# of the fp32 products, deterministic) and one kernel converts it to fp16; needs the host sort.
_EXACT_COMBINE = os.environ.get("EXL3_MOE_EXACT_COMBINE", "1") != "0"

# EXL3_MOE_DEDUP=1 (default when exl3_mgemv_dedup is built): deduplicate routed experts across tokens in a
# decode/spec-verify batch (T=2..8), loading each distinct expert's weights once instead of once per slot.
_MOE_DEDUP = os.environ.get("EXL3_MOE_DEDUP", "1") != "0"
_MOE_DEDUP_MIN_T = int(os.environ.get("EXL3_MOE_DEDUP_MIN_T", "2"))
# EXL3_MOE_PREFILL=0 (also read by the extension): the exact large-M path runs expert groups of reconstruct_batch +
# torch.bmm. Default when the extension has exl3_moe_prefill (patch 0014, gfx120x) and the layer's gate and up share
# a bit width (1..4) and every projection one codebook: two kernels per layer decode the trellis in registers,
# multiply with WMMA and fuse the rotations, silu and the fixed-point combine (no fp16 weights, no per-group launches).
_FUSED_PREFILL = os.environ.get("EXL3_MOE_PREFILL", "1") != "0" and hasattr(ext, "exl3_moe_prefill")
# EXL3_MOE_DEVICE_ROUTE=0: the fused path sorts the assignments on the host (one sync per MoE layer). Default when the
# extension has exl3_moe_route: one single-block kernel sorts them on the device, so prefill never waits on the host.
_DEVICE_ROUTE = os.environ.get("EXL3_MOE_DEVICE_ROUTE", "1") != "0" and hasattr(ext, "exl3_moe_route")
# EXL3_TORCH_HGEMM=1 (default): use torch.bmm (PyTorch hipBLASLt) instead of ext.hgemm_batched
# (which triggers hipblasGemmStridedBatchedEx + DevCtx::get_ws 16 MiB raw cudaMalloc -> +42 MiB VRAM).
_TORCH_HGEMM = os.environ.get("EXL3_TORCH_HGEMM", "1") != "0"


def _has_mgemv_dedup():
    return _MOE_DEDUP and hasattr(ext, "exl3_mgemv_dedup")

# multi-matrix GEMV slot limit (exl3_mgemv_try_launch: bszm <= 128); beyond it
# exl3_mgemm would fall back to the cooperative kernel, which we never want here
MGEMV_MAX_SLOTS = 128


def _ptr_table(t: torch.Tensor) -> torch.Tensor:
    """[E] int64 device tensor of per-expert row addresses of a stacked [E, ...] tensor."""
    assert t.is_contiguous()
    step = t[0].numel() * t.element_size()
    return t.data_ptr() + torch.arange(t.shape[0], dtype=torch.int64, device=t.device) * step


class _SmallWorkspace:
    """Scratch for the small-M path, shared by every layer with the same dims on a device
    (layers run sequentially on one stream). Sized for one chunk; never reallocated."""

    def __init__(self, device, H, I, top_k, chunk_tokens):
        S = chunk_tokens * top_k                       # slots per chunk
        S2 = min(2 * S, MGEMV_MAX_SLOTS)               # combined gate/up launch
        f16, f32 = torch.float16, torch.float32
        self.S, self.S2 = S, S2
        self.xs = torch.empty((max(S, S2), 1, H), dtype=f16, device=device)
        self.xs_had = torch.empty((max(S, S2), 1, H), dtype=f16, device=device)
        self.gu = torch.empty((2 * S, 1, I), dtype=f16, device=device)      # [gate rows | up rows]
        self.act = torch.empty((S, 1, I), dtype=f16, device=device)
        self.act_had = torch.empty((S, 1, I), dtype=f16, device=device)
        self.d = torch.empty((S, 1, H), dtype=f32, device=device)
        self.o = torch.empty((chunk_tokens, 1, H), dtype=f32, device=device)
        self.idx = torch.empty((1, max(S, S2)), dtype=torch.int64, device=device)
        self.w = torch.empty((chunk_tokens, 1, top_k), dtype=f32, device=device)
        # Deduplication tables for exl3_mgemv_dedup / _dedup_shared (up to chunk_tokens <= 16 tokens, <17 KiB)
        self.u_exp = torch.empty((S,), dtype=torch.int64, device=device)
        self.u_cnt = torch.empty((S,), dtype=torch.int32, device=device)
        self.u_tok = torch.empty((S * chunk_tokens,), dtype=torch.int32, device=device)
        self.u_slot = torch.empty((S * chunk_tokens,), dtype=torch.int32, device=device)
        # slot -> token (within chunk), and the doubled table for the combined launch
        tok = torch.arange(chunk_tokens, device=device).repeat_interleave(top_k)
        self.tok = tok
        self.tok2 = {}
        for T in range(1, S2 // (2 * top_k) + 1):
            t = tok[:T * top_k]
            self.tok2[T] = torch.cat([t, t]).contiguous()


_workspaces: dict = {}

_tk = None


def _triton_kernels():
    """Small-M epilogue kernels (Triton, built on first use)."""
    global _tk
    if _tk is None:
        import triton
        import triton.language as tl

        @triton.jit
        def moe_combine(d_ptr, w_ptr, o_ptr, H, o_stride, K: tl.constexpr, BLOCK: tl.constexpr):
            # o[t, h] = fp16(sum_j w[t, j] * d[t*K + j, h]), fp32 accumulation (the old fp32 bmm + copy)
            t = tl.program_id(0)
            offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = offs < H
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for j in tl.static_range(K):
                wj = tl.load(w_ptr + t * K + j).to(tl.float32)
                acc += wj * tl.load(d_ptr + (t * K + j) * H + offs, mask=m, other=0.0)
            tl.store(o_ptr + t * o_stride + offs, acc.to(tl.float16), mask=m)

        @triton.jit(do_not_specialize=["S", "E"])
        def moe_slot_index(ids_ptr, idx_ptr, S, E, BLOCK: tl.constexpr, DOUBLE: tl.constexpr):
            # idx[0, :S] = ids; with DOUBLE also idx[0, S:2S] = ids + E (the up half of the gate/up table)
            offs = tl.arange(0, BLOCK)
            m = offs < S
            v = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int64)
            tl.store(idx_ptr + offs, v, mask=m)
            if DOUBLE:
                tl.store(idx_ptr + S + offs, v + E, mask=m)

        @triton.jit
        def moe_route(logit_ptr, w_ptr, idx_ptr, S, E: tl.constexpr, TOPK: tl.constexpr, DOUBLE: tl.constexpr):
            # one token: softmax over E fp16 logits (fp32), top-k (ties -> lower index), renormalized weights;
            # writes w[t, :] (fp32) and the gate/up slot indices idx[t*k + j] (and idx[S + t*k + j] = id + E)
            t = tl.program_id(0)
            ar = tl.arange(0, E)
            lg = tl.load(logit_ptr + t * E + ar).to(tl.float32)
            p = tl.exp(lg - tl.max(lg, 0))
            p = p / tl.sum(p, 0)
            # NaN logits (CUDA graph capture runs on uninitialised inputs) must still give in-range expert ids:
            # with a NaN, `p == v` below matches nothing and the id would be E, a pointer past the expert tables
            p = tl.where(p == p, p, 0.0)
            sel = tl.zeros([TOPK], dtype=tl.float32)
            kar = tl.arange(0, TOPK)
            ids = tl.zeros([TOPK], dtype=tl.int64)
            for j in tl.static_range(TOPK):
                v = tl.max(p, 0)
                i = tl.minimum(tl.min(tl.where(p == v, ar, E), 0), E - 1)
                sel = tl.where(kar == j, v, sel)
                ids = tl.where(kar == j, i.to(tl.int64), ids)
                p = tl.where(ar == i, -1.0, p)
            sel = sel / tl.sum(sel, 0)
            tl.store(w_ptr + t * TOPK + kar, sel)
            tl.store(idx_ptr + t * TOPK + kar, ids)
            if DOUBLE:
                tl.store(idx_ptr + S + t * TOPK + kar, ids + E)

        @triton.jit
        def moe_combine_shared(d_ptr, w_ptr, o_ptr, sh_ptr, x_ptr, g_ptr, H, o_stride, sh_stride, x_stride,
                               K: tl.constexpr, BLOCK: tl.constexpr, HP: tl.constexpr):
            # o[t, h] = fp16(sum_j w[t, j] * d[t*K + j, h] + sigmoid(x[t] . g) * shared[t, h])
            t = tl.program_id(0)
            hs = tl.arange(0, HP)
            xv = tl.load(x_ptr + t * x_stride + hs, mask=hs < H, other=0.0).to(tl.float32)
            gv = tl.load(g_ptr + hs, mask=hs < H, other=0.0).to(tl.float32)
            gate = 1.0 / (1.0 + tl.exp(-tl.sum(xv * gv, 0)))
            offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = offs < H
            acc = gate * tl.load(sh_ptr + t * sh_stride + offs, mask=m, other=0.0).to(tl.float32)
            for j in tl.static_range(K):
                wj = tl.load(w_ptr + t * K + j).to(tl.float32)
                acc += wj * tl.load(d_ptr + (t * K + j) * H + offs, mask=m, other=0.0)
            tl.store(o_ptr + t * o_stride + offs, acc.to(tl.float16), mask=m)

        @triton.jit
        def moe_dedup_ids(ids_ptr, u_exp_ptr, u_cnt_ptr, u_slot_ptr,
                          T_CONST: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr, S_PAD: tl.constexpr):
            # Deduplicate pre-computed topk_ids [T_CONST, TOPK] -> (u_exp, u_cnt, u_slot).
            ar = tl.arange(0, E)
            slot_packed = tl.zeros([E], dtype=tl.int64)
            for t in tl.static_range(T_CONST):
                for j in tl.static_range(TOPK):
                    eid = tl.load(ids_ptr + t * TOPK + j).to(tl.int32)
                    nib = tl.full([E], 8 + j, dtype=tl.int64) << (4 * t)   # token 15 sets the sign bit
                    slot_packed = tl.where(ar == eid, slot_packed | nib, slot_packed)

            active = (slot_packed != 0).to(tl.int32)
            u_idx = tl.cumsum(active, axis=0) - 1
            U = tl.sum(active, axis=0)
            act_m = active != 0
            tl.store(u_exp_ptr + u_idx, ar.to(tl.int64), mask=act_m)
            cnt = tl.zeros([E], dtype=tl.int32)
            for t in tl.static_range(T_CONST):
                nib = ((slot_packed >> (4 * t)) & 15).to(tl.int32)
                has_t = nib >= 8
                slot_t = t * TOPK + (nib & 7)
                pos = u_idx * T_CONST + cnt
                tl.store(u_slot_ptr + pos, slot_t, mask=has_t)
                cnt = cnt + has_t.to(tl.int32)
            tl.store(u_cnt_ptr + u_idx, cnt, mask=act_m)

            S: tl.constexpr = T_CONST * TOPK
            s_offs = tl.arange(0, S_PAD)
            tail_m = (s_offs >= U) & (s_offs < S)
            tl.store(u_cnt_ptr + s_offs, tl.zeros([S_PAD], dtype=tl.int32), mask=tail_m)
            tl.store(u_exp_ptr + s_offs, tl.full([S_PAD], -1, dtype=tl.int64), mask=tail_m)

        @triton.jit
        def moe_route_dedup(
            logit_ptr, w_ptr, idx_ptr, u_exp_ptr, u_cnt_ptr, u_slot_ptr,
            T_CONST: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr, S_PAD: tl.constexpr,
            WRITE_IDX: tl.constexpr,
        ):
            # Single-block fused routing + deduplication for 2 <= T <= 16 tokens (4 bits per token in slot_packed).
            # Bitwise identical to moe_route + moe_dedup_ids (same fp32 softmax, NaN guard, lower-index tie break).
            ar = tl.arange(0, E)
            kar = tl.arange(0, TOPK)
            slot_packed = tl.zeros([E], dtype=tl.int64)
            S: tl.constexpr = T_CONST * TOPK

            for t in tl.static_range(T_CONST):
                lg = tl.load(logit_ptr + t * E + ar).to(tl.float32)
                p = tl.exp(lg - tl.max(lg, 0))
                p = p / tl.sum(p, 0)
                p = tl.where(p == p, p, 0.0)
                sel = tl.zeros([TOPK], dtype=tl.float32)
                ids = tl.zeros([TOPK], dtype=tl.int64)
                for j in tl.static_range(TOPK):
                    v = tl.max(p, 0)
                    i = tl.minimum(tl.min(tl.where(p == v, ar, E), 0), E - 1)
                    sel = tl.where(kar == j, v, sel)
                    if WRITE_IDX:
                        ids = tl.where(kar == j, i.to(tl.int64), ids)
                    nib = tl.full([E], 8 + j, dtype=tl.int64) << (4 * t)   # token 15 sets the sign bit
                    slot_packed = tl.where(ar == i, slot_packed | nib, slot_packed)
                    p = tl.where(ar == i, -1.0, p)
                sel = sel / tl.sum(sel, 0)
                tl.store(w_ptr + t * TOPK + kar, sel)
                if WRITE_IDX:
                    tl.store(idx_ptr + t * TOPK + kar, ids)
                    tl.store(idx_ptr + S + t * TOPK + kar, ids + E)

            active = (slot_packed != 0).to(tl.int32)
            u_idx = tl.cumsum(active, axis=0) - 1
            U = tl.sum(active, axis=0)
            act_m = active != 0
            tl.store(u_exp_ptr + u_idx, ar.to(tl.int64), mask=act_m)
            cnt = tl.zeros([E], dtype=tl.int32)
            for t in tl.static_range(T_CONST):
                nib = ((slot_packed >> (4 * t)) & 15).to(tl.int32)
                has_t = nib >= 8
                slot_t = t * TOPK + (nib & 7)
                pos = u_idx * T_CONST + cnt
                tl.store(u_slot_ptr + pos, slot_t, mask=has_t)
                cnt = cnt + has_t.to(tl.int32)
            tl.store(u_cnt_ptr + u_idx, cnt, mask=act_m)

            s_offs = tl.arange(0, S_PAD)
            tail_m = (s_offs >= U) & (s_offs < S)
            tl.store(u_cnt_ptr + s_offs, tl.zeros([S_PAD], dtype=tl.int32), mask=tail_m)
            tl.store(u_exp_ptr + s_offs, tl.full([S_PAD], -1, dtype=tl.int64), mask=tail_m)

        _tk = (moe_combine, moe_slot_index, moe_route, moe_combine_shared, moe_dedup_ids, moe_route_dedup)
    return _tk


def triton_cdiv(a, b):
    return (a + b - 1) // b


_fx = None
_FX_ONE = 4294967296.0                                         # 2^32: the accumulator's fixed-point scale


def _fx_kernels():
    """Prefill combine in int64 2^-32 fixed point: integer atomics are exact and order-independent."""
    global _fx
    if _fx is None:
        import triton
        import triton.language as tl

        @triton.jit
        def moe_acc_fx(d_ptr, flat_ptr, w_ptr, acc_ptr, H, K: tl.constexpr, ONE: tl.constexpr, BLOCK: tl.constexpr):
            # acc[a // K] += round(w[a] * d[r] * 2^32) for row r holding assignment a = flat[r] (pad rows: a < 0)
            r = tl.program_id(0)
            a = tl.load(flat_ptr + r)
            if a >= 0:
                offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
                m = offs < H
                v = tl.load(d_ptr + r.to(tl.int64) * H + offs, mask=m, other=0.0).to(tl.float32) * tl.load(w_ptr + a)
                tl.atomic_add(acc_ptr + (a // K) * H + offs, (v * ONE).to(tl.int64), mask=m, sem="relaxed")

        @triton.jit
        def moe_fx_out(acc_ptr, o_ptr, H, o_stride, ONE: tl.constexpr, BLOCK: tl.constexpr):
            t = tl.program_id(0)
            offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = offs < H
            v = tl.load(acc_ptr + t.to(tl.int64) * H + offs, mask=m, other=0).to(tl.float64) * (1.0 / ONE)
            tl.store(o_ptr + t.to(tl.int64) * o_stride + offs, v.to(tl.float16), mask=m)

        _fx = (moe_acc_fx, moe_fx_out)
    return _fx


def _slot_index(ids_flat, idx, S, E, double):
    if _FUSED_COMBINE:
        _triton_kernels()[1][(1,)](ids_flat, idx, S, E, BLOCK=max(16, 1 << (S - 1).bit_length()), DOUBLE=double)
        return
    idx[:, :S].copy_(ids_flat)
    if double:
        torch.add(ids_flat, E, out=idx[:, S:2 * S])


class Exl3Experts:
    """Routed experts of one EXL3 MoE layer. Construct (or `Exl3Experts.empty(...)`), fill
    the stacked tensors in place, call finalize(), then forward(x, topk_ids, topk_weights).

    Tensors must be filled with copy_ (pointer tables built by finalize() hold their
    addresses); call finalize() again if any of them is replaced."""

    def __init__(
        self,
        gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        up: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        down: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        K: tuple[int, int, int],
        top_k: int,
        codebook: tuple = ((True, False), (True, False), (True, False)),
        max_tokens: int = 64,
        large_m_threshold: int = 64,
        act_limit: float = 0.0,
        large_group_experts: int = 16,
        large_group_rows: int = 8192,
        large_pad_max: float = 1.1,
    ):
        """gate/up/down: (trellis, suh, svh) stacked per expert, shapes as in the module doc.
        K: bits per weight of (gate, up, down). codebook: (mcg, mul1) per projection.
        max_tokens: tokens per small-M chunk is min(max_tokens, 128 // top_k); the small-M
        path handles any M by chunking, max_tokens only sizes the scratch.
        large_m_threshold: M above this takes the batched path (eager only) when it runs expert groups; with the
        fused prefill kernels the threshold is fused_m_threshold (EXL3_MOE_FUSED_M, 32).
        large_group_*: batched-path grouping (experts per group, padded rows per group,
        padded/real row budget)."""
        self.gate_trellis, self.gate_suh, self.gate_svh = gate
        self.up_trellis, self.up_suh, self.up_svh = up
        self.down_trellis, self.down_suh, self.down_svh = down
        self.K_gate, self.K_up, self.K_down = (int(k) for k in K)
        self.cb_gate, self.cb_up, self.cb_down = (tuple(bool(f) for f in cb) for cb in codebook)
        self.top_k = int(top_k)
        self.E = self.gate_trellis.shape[0]
        self.H = self.gate_suh.shape[1]
        self.I = self.gate_svh.shape[1]
        self.device = self.gate_trellis.device
        self.chunk_tokens = max(1, min(int(max_tokens), MGEMV_MAX_SLOTS // self.top_k))
        self.large_m_threshold = int(large_m_threshold)
        # the fused prefill kernels beat the small-M path from ~32 rows (layer 20: 1.2x at 48, 1.5x at 64, 3.8x at
        # 192), the expert-group path only from ~200; used while the fused path is available
        self.fused_m_threshold = int(os.environ.get("EXL3_MOE_FUSED_M", "32"))
        self.act_limit = float(act_limit)
        self.large_group_experts = int(large_group_experts)
        self.large_group_rows = int(large_group_rows)
        self.large_pad_max = float(large_pad_max)
        self._finalized = False

    @classmethod
    def empty(cls, num_experts, hidden, intermediate, K, top_k, device, **kw) -> "Exl3Experts":
        """Allocate uninitialized stacked tensors for a weight loader to fill by expert index."""
        E, H, I = num_experts, hidden, intermediate
        Kg, Ku, Kd = K

        def proj(k, n, KK):
            return (torch.empty((E, k // 16, n // 16, 16 * KK), dtype=torch.int16, device=device),
                    torch.empty((E, k), dtype=torch.float16, device=device),
                    torch.empty((E, n), dtype=torch.float16, device=device))

        return cls(proj(H, I, Kg), proj(H, I, Ku), proj(I, H, Kd), K, top_k, **kw)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {f"{p}_{t}": getattr(self, f"{p}_{t}")
                for p in ("gate", "up", "down") for t in ("trellis", "suh", "svh")}

    # ------------------------------------------------------------------------------------
    def finalize(self, warmup: bool = True):
        E, H, I = self.E, self.H, self.I
        tc = self.top_k
        assert H % 128 == 0 and I % 128 == 0, "EXL3 dims must be multiples of 128"
        assert 1 <= tc <= MGEMV_MAX_SLOTS // 2
        for p, k, n, KK in (("gate", H, I, self.K_gate), ("up", H, I, self.K_up), ("down", I, H, self.K_down)):
            tr, su, sv = (getattr(self, f"{p}_{t}") for t in ("trellis", "suh", "svh"))
            assert 1 <= KK <= 8, f"{p}: K={KK} outside 1..8"
            assert tr.dtype == torch.int16 and tuple(tr.shape) == (E, k // 16, n // 16, 16 * KK), \
                f"{p}_trellis {tuple(tr.shape)} {tr.dtype}"
            assert su.dtype == torch.float16 and tuple(su.shape) == (E, k), f"{p}_suh {tuple(su.shape)}"
            assert sv.dtype == torch.float16 and tuple(sv.shape) == (E, n), f"{p}_svh {tuple(sv.shape)}"
            for t in (tr, su, sv):
                assert t.is_contiguous() and t.device == self.device
        for cb in (self.cb_gate, self.cb_up, self.cb_down):
            assert not (cb[0] and cb[1]), "mcg and mul1 are exclusive"

        # pointer tables, [E] int64 (combined gate/up: [2E], gate first)
        self.ptr = {p: tuple(_ptr_table(getattr(self, f"{p}_{t}")) for t in ("trellis", "suh", "svh"))
                    for p in ("gate", "up", "down")}
        self.gu_fusable = (self.K_gate == self.K_up and self.cb_gate == self.cb_up)
        self._fused_ok = (_FUSED_PREFILL and self.gu_fusable and self.cb_gate == self.cb_down
                          and 2 <= self.K_gate <= 4 and 2 <= self.K_down <= 4
                          and all(t.is_contiguous() for t in (self.gate_suh, self.gate_svh, self.up_suh,
                                                              self.up_svh, self.down_suh, self.down_svh)))
        self.ptr_gu = tuple(torch.cat([g, u]).contiguous() for g, u in zip(self.ptr["gate"], self.ptr["up"]))

        key = (self.device, H, I, tc, self.chunk_tokens)
        ws = _workspaces.get(key)
        if ws is None:
            ws = _workspaces[key] = _SmallWorkspace(self.device, H, I, tc, self.chunk_tokens)
        self.ws = ws
        self._finalized = True

        if warmup:
            # first mgemv call allocates the extension's per-device parameter block (a
            # cudaMalloc, which must not happen under graph capture)
            x = torch.zeros((1, H), dtype=torch.float16, device=self.device)
            ids = torch.arange(tc, dtype=torch.int32, device=self.device).view(1, tc) % E
            w = torch.full((1, tc), 1.0 / tc, dtype=torch.float32, device=self.device)
            self.forward(x, ids, w)
            if self.chunk_tokens * tc * 2 > MGEMV_MAX_SLOTS:
                n = self.chunk_tokens
                self.forward(x.expand(n, H).contiguous(), ids.expand(n, tc).contiguous(),
                             w.expand(n, tc).contiguous())
        return self

    # ------------------------------------------------------------------------------------
    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                out: torch.Tensor | None = None, path: str = "auto") -> torch.Tensor:
        """x [M, H] fp16, topk_ids [M, k] int (int32 or int64), topk_weights [M, k] float.
        Returns [M, H] fp16 (written into `out` if given, else freshly allocated).
        path: "auto" | "small" | "large" (large is refused while a graph is capturing)."""
        assert self._finalized, "call finalize() after loading"
        M = x.shape[0]
        if M == 0:
            return torch.empty((0, self.H), dtype=torch.float16, device=x.device) if out is None else out
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        if path == "auto":
            thr = self.fused_m_threshold if self._fused_ok else self.large_m_threshold
            path = "large" if M > thr else "small"
        if path == "large" and torch.cuda.is_current_stream_capturing():
            path = "small"
        if path == "large":
            return self._forward_large(x, topk_ids, topk_weights, out)  # allocates out last when not given
        if out is None:
            out = torch.empty((M, self.H), dtype=torch.float16, device=x.device)
        T = self.chunk_tokens
        for c0 in range(0, M, T):
            c1 = min(c0 + T, M)
            self._chunk_small(x[c0:c1], topk_ids[c0:c1], topk_weights[c0:c1], out[c0:c1])
        return out

    __call__ = forward

    # ------------------------------------------------------------------------------------
    def decode_ready(self, T: int) -> bool:
        """forward_decode handles T tokens: one small-M chunk with gate and up in one launch."""
        return 1 <= T <= self.chunk_tokens and self.gu_fusable and 2 * T * self.top_k <= MGEMV_MAX_SLOTS \
            and (self.E & (self.E - 1)) == 0 and (self.top_k & (self.top_k - 1)) == 0

    def _can_dedup(self, T: int, max_t: int = 8) -> bool:
        """Deduplicated routing tables for T tokens. max_t > 8: only for exl3_mgemv_dedup_shared, which takes up to
        16 tokens (exl3_mgemv_dedup_shared_max_t) and has no multi-matrix slot limit."""
        S = T * self.top_k
        return (_has_mgemv_dedup() and _MOE_DEDUP_MIN_T <= T <= min(max_t, self.chunk_tokens) and self.top_k <= 8
                and self.gu_fusable and (max_t > 8 or 2 * S <= MGEMV_MAX_SLOTS)
                and (self.E & (self.E - 1)) == 0
                and (self.cb_gate[0] != self.cb_gate[1]) and (self.cb_down[0] != self.cb_down[1]))

    def forward_decode(self, x, router_logits, shared, shared_gate_w, out=None):
        """Whole MoE layer output for a few tokens (decode): routing from the router's logits (softmax, top-k,
        renormalized), the routed experts, and the shared expert's output `shared` [T, H] scaled by
        sigmoid(x . shared_gate_w) and added, in 5 kernels besides the two GEMVs: route, gate/up GEMV,
        silu_mul, down GEMV, combine. Check decode_ready(T) first."""
        T, H, k = x.shape[0], self.H, self.top_k
        if out is None:
            out = torch.empty((T, H), dtype=torch.float16, device=x.device)
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        S = T * k
        ws = self.ws
        w = ws.w[:T].view(T, k)
        lg = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
        tk = _triton_kernels()
        if self._can_dedup(T):
            s_pad = max(16, 1 << (S - 1).bit_length())
            u_exp, u_cnt = ws.u_exp[:S], ws.u_cnt[:S]
            u_slot = ws.u_slot[:S * T].view(S, T)
            tk[5][(1,)](lg, w, ws.idx, u_exp, u_cnt, u_slot,
                        T_CONST=T, E=self.E, TOPK=k, S_PAD=s_pad, WRITE_IDX=True, num_warps=4)
            self._chunk_small_dedup(x, w, out, ws.idx[0, :2 * S], u_exp, u_cnt, u_slot,
                                    shared=(shared, x, shared_gate_w))
            return out
        tk[2][(T,)](lg, w, ws.idx, S, E=self.E, TOPK=k, DOUBLE=True)
        self._chunk_small(x, None, w, out, routed=True, shared=(shared, x, shared_gate_w))
        return out

    def _chunk_small_dedup(self, x, w, out, flat_ids, u_exp, u_cnt, u_slot, shared=None):
        ws, k, E, H, I = self.ws, self.top_k, self.E, self.H, self.I
        T = x.shape[0]
        S = T * k
        mcg_g, mul1_g = self.cb_gate
        mcg_d, mul1_d = self.cb_down
        gu = ws.gu[:2 * S]
        ext.exl3_mgemv_dedup(
            x, self.ptr_gu[0], gu.view(2 * S, I), self.ptr_gu[1], ws.xs_had[:2 * S].view(2 * S, H),
            self.ptr_gu[2], flat_ids, u_exp, u_cnt, u_slot, True, E, k, self.K_gate, mcg_g, mul1_g)
        g, u = gu[:S], gu[S:2 * S]
        act = ws.act[:S]
        ext.silu_mul(g, u, act, self.act_limit)
        d = ws.d[:S]
        pd = self.ptr["down"]
        ext.exl3_mgemv_dedup(
            act.view(S, I), pd[0], d.view(S, H), pd[1], ws.act_had[:S].view(S, I),
            pd[2], flat_ids[:S], u_exp, u_cnt, u_slot, False, 0, k, self.K_down, mcg_d, mul1_d)
        if shared is not None:
            sh, xs, gw = shared
            BLOCK = 256
            _triton_kernels()[3][(T, triton_cdiv(H, BLOCK))](
                d, w, out, sh, xs, gw, H, out.stride(0), sh.stride(0), xs.stride(0),
                K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
            return
        if _FUSED_COMBINE and out.stride(-1) == 1:
            BLOCK = 256
            _triton_kernels()[0][(T, triton_cdiv(H, BLOCK))](d, w.contiguous(), out, H, out.stride(0),
                                                             K=k, BLOCK=BLOCK)
            return
        wv = ws.w[:T]
        wv.view(T, k).copy_(w)
        o = ws.o[:T]
        torch.bmm(wv, d.view(T, k, H), out=o)
        out.copy_(o.view(T, H))

    def _chunk_small(self, x, ids, w, out, routed=False, shared=None):
        ws, k, E, H, I = self.ws, self.top_k, self.E, self.H, self.I
        T = x.shape[0]
        S = T * k
        if not routed and self._can_dedup(T):
            ids_flat = ids.reshape(1, S)
            _slot_index(ids_flat, ws.idx, S, E, True)
            s_pad = max(16, 1 << (S - 1).bit_length())
            u_exp, u_cnt = ws.u_exp[:S], ws.u_cnt[:S]
            u_slot = ws.u_slot[:S * T].view(S, T)
            _triton_kernels()[4][(1,)](ws.idx[0, :S], u_exp, u_cnt, u_slot,
                                       T_CONST=T, E=E, TOPK=k, S_PAD=s_pad, num_warps=4)
            self._chunk_small_dedup(x, w, out, ws.idx[0, :2 * S], u_exp, u_cnt, u_slot, shared=shared)
            return
        mcg_g, mul1_g = self.cb_gate
        mcg_u, mul1_u = self.cb_up
        mcg_d, mul1_d = self.cb_down
        ids_flat = None if routed else ids.reshape(1, S)
        idx = ws.idx

        if self.gu_fusable and 2 * S <= MGEMV_MAX_SLOTS:
            # gate + up in one multi-matrix GEMV: slots [0, S) gate, [S, 2S) up
            if not routed:
                _slot_index(ids_flat, idx, S, E, True)
            if T == 1:
                A = x.view(1, 1, H)                    # bszm_in == 1: every slot reads row 0
                A_had = ws.xs_had[:2 * S]
            else:
                torch.index_select(x, 0, ws.tok2[T], out=ws.xs[:2 * S].view(2 * S, H))
                A, A_had = ws.xs[:2 * S], ws.xs_had[:2 * S]
            gu = ws.gu[:2 * S]
            ext.exl3_mgemm(A, self.ptr_gu[0], gu, self.ptr_gu[1], A_had, self.ptr_gu[2],
                           idx[:, :2 * S], None, self.K_gate, -1, mcg_g, mul1_g, -1, -1, 0)
            g, u = gu[:S], gu[S:2 * S]
        else:
            _slot_index(ids_flat, idx, S, E, False)
            if T == 1:
                A = x.view(1, 1, H)
            else:
                torch.index_select(x, 0, ws.tok[:S], out=ws.xs[:S].view(S, H))
                A = ws.xs[:S]
            A_had = ws.xs_had[:S]
            g, u = ws.gu[:S], ws.gu[S:2 * S]
            pg, pu = self.ptr["gate"], self.ptr["up"]
            ext.exl3_mgemm(A, pg[0], g, pg[1], A_had, pg[2], idx[:, :S], None,
                           self.K_gate, -1, mcg_g, mul1_g, -1, -1, 0)
            ext.exl3_mgemm(A, pu[0], u, pu[1], A_had, pu[2], idx[:, :S], None,
                           self.K_up, -1, mcg_u, mul1_u, -1, -1, 0)

        act = ws.act[:S]
        ext.silu_mul(g, u, act, self.act_limit)
        d = ws.d[:S]
        pd = self.ptr["down"]
        ext.exl3_mgemm(act, pd[0], d, pd[1], ws.act_had[:S], pd[2], idx[:, :S], None,
                       self.K_down, -1, mcg_d, mul1_d, -1, -1, 0)
        # weighted sum over the k slots of each token, fp32
        if shared is not None:
            sh, xs, g = shared
            BLOCK = 256
            _triton_kernels()[3][(T, triton_cdiv(H, BLOCK))](
                d, w, out, sh, xs, g, H, out.stride(0), sh.stride(0), xs.stride(0),
                K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
            return
        if _FUSED_COMBINE and out.stride(-1) == 1:
            BLOCK = 256
            _triton_kernels()[0][(T, triton_cdiv(H, BLOCK))](d, w.contiguous(), out, H, out.stride(0),
                                                             K=k, BLOCK=BLOCK)
            return
        wv = ws.w[:T]
        wv.view(T, k).copy_(w)
        o = ws.o[:T]
        torch.bmm(wv, d.view(T, k, H), out=o)
        out.copy_(o.view(T, H))

    # ------------------------------------------------------------------------------------
    def _forward_large(self, x, ids, w, out):
        """Eager prefill: one host sync (per-expert counts), batched reconstruct tier."""
        if self._fused_ok and _DEVICE_ROUTE:
            r = self._forward_large_fused(x, ids, w, out)
            if r is not None:
                return r
        if _HOST_SORT and _EXACT_COMBINE:
            if self._fused_ok:
                r = self._forward_large_fused(x, ids, w, out)
                if r is not None:
                    return r
            return self._forward_large_exact(x, ids, w, out)
        M, H, I, E, k = x.shape[0], self.H, self.I, self.E, self.top_k
        dev = x.device
        if out is None:
            out = torch.empty((M, H), dtype=torch.float16, device=dev)
        if _HOST_SORT:
            # the one host sync moves here: sort the (M * top_k) assignments on the CPU. torch.argsort on the
            # GPU loads ~60 MiB of radix-sort code objects into VRAM for this alone (memory round 3)
            flat_h = ids.reshape(-1).cpu().numpy()
            A = flat_h.shape[0]
            order = torch.from_numpy(np.argsort(flat_h, kind="stable")).to(dev)
            cl = np.bincount(flat_h, minlength=E).tolist()
        else:
            flat = ids.reshape(-1).to(torch.int64)
            A = flat.numel()
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=E)
        # sentinel-extended sorted assignment tables: pads read token M (a zero row) with
        # weight 0 and land in the accumulator's sink row M
        tok_ext = torch.empty(A + 1, dtype=torch.int64, device=dev)
        torch.div(order, k, rounding_mode="floor", out=tok_ext[:A])
        tok_ext[A] = M
        w_ext = torch.zeros(A + 1, dtype=torch.float32, device=dev)
        w_ext[:A] = w.reshape(-1).to(torch.float32)[order]
        x_ext = torch.zeros((M + 1, H), dtype=torch.float16, device=dev)
        x_ext[:M] = x
        acc = torch.zeros((M + 1, H), dtype=torch.float32, device=dev)

        if not _HOST_SORT:
            cl = counts.tolist()                       # host sync
        starts, s = [], 0
        for c in cl:
            starts.append(s)
            s += c
        for grp in self._plan_groups([e for e in range(E) if cl[e] > 0], cl):
            self._run_group(grp, [starts[e] for e in grp], [cl[e] for e in grp],
                            x_ext, tok_ext, w_ext, acc, A)
        out.copy_(acc[:M])
        return out

    def _plan_groups(self, experts, cl):
        order = sorted(experts, key=lambda e: -cl[e])
        groups, cur, cmax, real = [], [], 0, 0
        for e in order:
            c = cl[e]
            if cur:
                nb = len(cur) + 1
                if (nb > self.large_group_experts or nb * cmax > self.large_group_rows
                        or nb * cmax > self.large_pad_max * (real + c)):
                    groups.append(cur)
                    cur = []
            if not cur:
                cmax, real = c, 0
            cur.append(e)
            real += c
        if cur:
            groups.append(cur)
        return groups

    def _forward_large_fused(self, x, ids, w, out):
        """Large-M MoE in two kernels (exl3_moe_prefill): the assignments are sorted by expert (exl3_moe_route on the
        device, or on the host) into 64-row work items; gate/up + silu write act [A, I] in sorted order, down adds
        the weighted outputs into an int64 fixed-point accumulator (exact, deterministic, as _forward_large_exact).
        None if the extension declines."""
        M, H, I, E, k = x.shape[0], self.H, self.I, self.E, self.top_k
        dev = x.device
        # acc (int64 [M, H]) and act (fp16 [A, I]) live in ops._wbuf, the persistent fp16 recon buffer reserved at
        # load (idle during MoE), so the layer allocates only its output. A chunk too large for it (more than 1,365
        # tokens at H 2,048 / I 512 / top-8 in 32 MiB) runs as token sub-chunks that fit: the weights are decoded once
        # per sub-chunk, and VRAM stays at the output.
        raw = None
        if os.environ.get("EXL3_MOE_SHARE_WBUF", "1") != "0":
            from .ops import _wbuf
            wb = _wbuf.get(dev)
            if wb is not None:
                raw = wb.view(torch.uint8)
                fit = raw.numel() // (H * 8 + k * I * 2)
                if 0 < fit < M:
                    if out is None:
                        out = torch.empty((M, H), dtype=torch.float16, device=dev)
                    n = -(-M // fit)
                    step = -(-M // n)
                    for s in range(0, M, step):
                        if self._forward_large_fused(x[s:s + step], ids[s:s + step], w[s:s + step],
                                                     out[s:s + step]) is None:
                            return None
                    return out
                if fit == 0:
                    raw = None
        A = M * k
        if _DEVICE_ROUTE:
            nw = 2 * (triton_cdiv(A, 64) + min(A, E))           # bound on the work items, padded with expert -1
            tab = torch.empty(nw + A + 2 * E, dtype=torch.int32, device=dev)
            work_d, order_d = tab[:nw].view(-1, 2), tab[nw:nw + A]
            starts_d, counts_d = tab[nw + A:nw + A + E], tab[nw + A + E:]
            ext.exl3_moe_route(ids.reshape(-1).to(torch.int32).contiguous(), order_d, starts_d, counts_d, work_d)
        else:
            flat_h = ids.reshape(-1).cpu().numpy()             # the one host sync
            order = np.argsort(flat_h, kind="stable")
            cl = np.bincount(flat_h, minlength=E)
            starts = np.cumsum(cl) - cl
            ex = np.flatnonzero(cl)
            nb = (cl[ex] + 63) // 64                           # work items (expert, first row) of up to 64 rows
            first = np.repeat(np.cumsum(nb) - nb, nb)
            work = np.stack([np.repeat(ex, nb), (np.arange(int(nb.sum())) - first) * 64], 1)
            tab = torch.from_numpy(np.concatenate([work.ravel(), order, starts, cl]).astype(np.int32)).to(dev)
            nw = work.size
            work_d, order_d = tab[:nw].view(-1, 2), tab[nw:nw + A]
            starts_d, counts_d = tab[nw + A:nw + A + E], tab[nw + A + E:]
        wf = w.reshape(-1).to(torch.float32).contiguous()
        acc_b, act_b = M * H * 8, A * I * 2
        if raw is not None:
            acc = raw[:acc_b].view(torch.int64).view(M, H)
            acc.zero_()
            act = raw[acc_b:acc_b + act_b].view(torch.float16).view(A, I)
        else:
            act = torch.empty((A, I), dtype=torch.float16, device=dev)
            acc = torch.zeros((M, H), dtype=torch.int64, device=dev)
        cb = self.cb_gate
        if not ext.exl3_moe_prefill(x.contiguous(), order_d, starts_d, counts_d, work_d, self.ptr["gate"][0],
                                    self.ptr["up"][0], self.ptr["down"][0], self.gate_suh, self.gate_svh,
                                    self.up_suh, self.up_svh, self.down_suh, self.down_svh, wf, act, acc,
                                    self.K_gate, self.K_up, self.K_down, cb[0], cb[1], self.act_limit):
            self._fused_ok = False
            return None
        del act
        if out is None:
            out = torch.empty((M, H), dtype=torch.float16, device=dev)
        _, fx_out = _fx_kernels()
        fx_out[(M, triton_cdiv(H, 1024))](acc, out, H, out.stride(0), ONE=_FX_ONE, BLOCK=1024)
        return out

    def _forward_large_exact(self, x, ids, w, out):
        """_forward_large with an exact, deterministic combine and fewer launches: the host plans every group from
        the sorted assignments it already copies there (one table upload per layer), and each group's down output is
        added into an int64 fixed-point accumulator by moe_acc_fx."""
        M, H, E, k = x.shape[0], self.H, self.E, self.top_k
        dev = x.device
        flat_h = ids.reshape(-1).cpu().numpy()                 # the one host sync
        A = flat_h.shape[0]
        order = np.argsort(flat_h, kind="stable")
        cl = np.bincount(flat_h, minlength=E)
        starts = np.cumsum(cl) - cl
        # group rows b * cmax + i hold assignment a = order[starts[e_b] + i] for i < cl[e_b] (a = token * k + j);
        # pad rows (flat -1) read token 0 and are skipped by moe_acc_fx
        rowflat, gids, plan, off = [], [], [], 0
        for grp in self._plan_groups(np.flatnonzero(cl).tolist(), cl.tolist()):
            g = np.asarray(grp, dtype=np.int64)
            c = cl[g]
            B, cmax = len(grp), int(c.max())
            ar = np.arange(cmax)
            valid = ar < c[:, None]
            rowflat.append(np.where(valid, order[np.where(valid, starts[g][:, None] + ar, 0)], -1).ravel())
            gids.append(g)
            plan.append((B, cmax, off))
            off += B * cmax
        rf = np.concatenate(rowflat)
        tab = torch.from_numpy(np.concatenate([rf, np.maximum(rf, 0) // k] + gids)).to(dev)
        flat_d, tok_d, gid_d = tab[:off], tab[off:2 * off], tab[2 * off:]
        wf = w.reshape(-1).to(torch.float32)
        acc = torch.zeros((M, H), dtype=torch.int64, device=dev)
        acc_fx, fx_out = _fx_kernels()
        BLOCK = 1024
        gi = 0
        for B, cmax, o in plan:
            R = B * cmax
            d = self._group_mlp(gid_d[gi:gi + B], B, cmax, x, tok_d[o:o + R], lean=True)
            acc_fx[(R, triton_cdiv(H, BLOCK))](d, flat_d[o:o + R], wf, acc, H, K=k, ONE=_FX_ONE, BLOCK=BLOCK)
            del d                                              # free before the next group allocates its rows
            gi += B
        if out is None:                                        # allocated after the groups: not live at their peak
            out = torch.empty((M, H), dtype=torch.float16, device=dev)
        fx_out[(M, triton_cdiv(H, BLOCK))](acc, out, H, out.stride(0), ONE=_FX_ONE, BLOCK=BLOCK)
        return out

    def _run_group(self, grp, starts, counts, x_ext, tok_ext, w_ext, acc, A):
        dev = x_ext.device
        B, cmax = len(grp), max(counts)
        meta = torch.tensor([grp, starts, counts], dtype=torch.int64).to(dev, non_blocking=True)
        ids_d = meta[0]
        ar = torch.arange(cmax, device=dev)
        src = meta[1].unsqueeze(1) + ar.unsqueeze(0)
        src = torch.where(ar.unsqueeze(0) < meta[2].unsqueeze(1), src, A).view(-1)
        tok = tok_ext.index_select(0, src)
        wv = w_ext.index_select(0, src)
        d = self._group_mlp(ids_d, B, cmax, x_ext, tok)
        if d.dtype != torch.float32:
            d = d.float()
        d.mul_(wv.unsqueeze(1))
        acc.index_add_(0, tok, d)

    def _group_mlp(self, ids_d, B, cmax, x, tok, lean=False):
        """One expert group: rows x[tok] (expert b's rows at b * cmax, B * cmax of them) -> down output
        [B * cmax, H] fp16 (fp32 without EXL3_TORCH_HGEMM). lean: gather the rows once per projection and rotate
        every projection's input in place (one more gather, ~R x H x 2 bytes less at the peak)."""
        H, I = self.H, self.I
        dev = x.device
        R = B * cmax

        def proj(xin, p, n, K, cb, out_dtype, wshape):
            # xin [R, k] fp16 (unrotated) -> [R, n]: had(xin * suh) @ W_inner, then had(.) * svh
            tr_p, _, _ = self.ptr[p]
            W = weights().view(wshape)
            ext.reconstruct_batch(W, tr_p.index_select(0, ids_d), K, cb[0], cb[1])
            xh = xin if lean else torch.empty_like(xin)
            ext.had_r_128_batch(xin, xh, getattr(self, f"{p}_suh"), None, ids_d, cmax, 1.0)
            y = torch.empty((B, cmax, n), dtype=out_dtype, device=dev)
            if _TORCH_HGEMM and out_dtype == torch.float16:
                torch.bmm(xh.view(B, cmax, -1), W, out=y)
            else:
                ext.hgemm_batched(xh.view(B, cmax, -1), W, y)
            y2 = y.view(R, n)
            ext.had_r_128_batch(y2, y2, None, getattr(self, f"{p}_svh"), ids_d, cmax, 1.0)
            return y2

        wbuf = []

        def weights():
            # fp16 weights for reconstruct_batch, taken on first use. Reuses
            # ops._wbuf (32 MiB persistent fp16 recon buffer, idle during MoE) when B*H*I fits; avoids variable-size
            # 2..32 MiB Wbuf allocations and caching-allocator fragmentation during prefill.
            if not wbuf:
                need_w = B * H * I
                if os.environ.get("EXL3_MOE_SHARE_WBUF", "1") != "0":
                    from .ops import _wbuf, _weight_buffer
                    existing = _wbuf.get(dev)
                    if existing is not None and existing.numel() >= need_w:
                        wbuf.append(_weight_buffer(dev, need_w))
                if not wbuf:
                    wbuf.append(torch.empty(need_w, dtype=torch.float16, device=dev))
            return wbuf[0]

        if lean:
            g = proj(x.index_select(0, tok), "gate", I, self.K_gate, self.cb_gate, torch.float16, (B, H, I))
            u = proj(x.index_select(0, tok), "up", I, self.K_up, self.cb_up, torch.float16, (B, H, I))
        else:
            xs = x.index_select(0, tok)                                   # [R, H]
            g = proj(xs, "gate", I, self.K_gate, self.cb_gate, torch.float16, (B, H, I))
            u = proj(xs, "up", I, self.K_up, self.cb_up, torch.float16, (B, H, I))
            del xs
        ext.silu_mul(g, u, u, self.act_limit)
        del g
        return proj(u, "down", H, self.K_down, self.cb_down,
                    torch.float16 if _TORCH_HGEMM else torch.float32, (B, I, H))
