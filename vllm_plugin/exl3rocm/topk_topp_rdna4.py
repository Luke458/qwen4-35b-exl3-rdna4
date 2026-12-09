"""EXL3_ROCM_TRITON_TOPK_TOPP=1: RDNA4-safe Triton top-k / top-p masking and HiSparse block-id sort.

Upstream vLLM enables its Triton top-k/top-p kernel only on CDNA3/4 (`get_cdna_version() in (3, 4)`),
so gfx1201 falls back to `torch.sort` on the first sampled request, permanently loading ~64-70 MiB of
`libtorch_hip` radix-sort GPU code objects into VRAM. HiSparse's `hisparse_prefill_staging_remap` also
calls `torch.sort` on <= ~128 int32 block IDs during long prefill.

This module replaces both with compact, non-cooperative, near-zero-workspace Triton kernels (no persistent
grid barriers that can deadlock on RDNA4 WGP pairing, `do_not_specialize` so each compiles once):
  1. `apply_top_k_top_p_rdna4`:
     - Fast path (~30-45 us on 248k vocab, all 32 WGPs in parallel, zero host sync):
       (a) 32-split online softmax scan finds exact (row_max, sum_exp, min_chunk_max);
       (b) 32-split gather collects candidates >= max(row_max - 12, min_chunk_max) (<= 1024);
       (c) 1-block `tl.sort` resolves exact top-k and top-p thresholds if candidates cover (k, p);
       (d) 32-split mask applies the thresholds in place.
     - Exact fallback (only for rows where candidates did not cover k/p, e.g. uniform ties or huge k):
       4-bit radix selection over order-preserving uint32 keys, 100% exact on any distribution.
  2. `sort_nonneg_i32_triton`: single-block `tl.sort` on packed `(val << 32) | idx` uint64 keys for HiSparse's
     small non-negative int32 block-ID remap (N <= 4096).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger("vllm.exl3rocm")

ENV = "EXL3_ROCM_TRITON_TOPK_TOPP"
SORT_ENV = "EXL3_HISPARSE_TRITON_SORT"

_SPLITS = 64
_MAX_CANDS = 1024
_KERNELS = None
_WS: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_ws(device: torch.device, rows: int) -> dict[str, torch.Tensor]:
    ws = _WS.get(device)
    if ws is None or ws["chunk_max"].shape[0] < rows:
        cap = max(rows, 16)
        _WS[device] = ws = {
            "chunk_max": torch.empty((cap, _SPLITS), dtype=torch.float32, device=device),
            "chunk_sum": torch.empty((cap, _SPLITS), dtype=torch.float32, device=device),
            "cands": torch.empty((cap, _MAX_CANDS), dtype=torch.uint64, device=device),
            "cand_cnt": torch.empty((cap,), dtype=torch.int32, device=device),
            "thresh_k": torch.empty((cap,), dtype=torch.uint32, device=device),
            "thresh_p": torch.empty((cap,), dtype=torch.uint32, device=device),
            "tie_idx": torch.empty((cap,), dtype=torch.int32, device=device),
            "fast_ok": torch.empty((cap,), dtype=torch.int32, device=device),
        }
    return ws


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["vocab", "stride"])
        def _scan_splits_kernel(
            logits_ptr,
            stride,
            chunk_max_ptr,
            chunk_sum_ptr,
            cand_cnt_ptr,
            fast_ok_ptr,
            vocab,
            SPLITS: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            sp = tl.program_id(1)
            if sp == 0:
                tl.store(cand_cnt_ptr + row, 0)
                tl.store(fast_ok_ptr + row, 0)
            row_ptr = logits_ptr + row * stride
            neg_inf = -float("inf")
            m = tl.full((), neg_inf, dtype=tl.float32)
            s = tl.zeros((), dtype=tl.float32)
            step = SPLITS * BLOCK
            for pos in range(sp * BLOCK, vocab, step):
                offs = pos + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                bm = tl.max(x, axis=0)
                new_m = tl.maximum(m, bm)
                # Guard -inf - (-inf) -> NaN when all elements are -inf
                scale_old = tl.where(new_m > neg_inf, tl.exp(m - new_m), 0.0)
                w = tl.where(valid & (x > neg_inf), tl.exp(x - new_m), 0.0)
                s = s * scale_old + tl.sum(w, axis=0)
                m = new_m
            tl.store(chunk_max_ptr + row * SPLITS + sp, m)
            tl.store(chunk_sum_ptr + row * SPLITS + sp, s)

        @triton.jit(do_not_specialize=["vocab", "stride"])
        def _gather_cands_kernel(
            logits_ptr,
            stride,
            k_ptr,
            p_ptr,
            chunk_max_ptr,
            cands_ptr,
            cand_cnt_ptr,
            vocab,
            HAS_K: tl.constexpr,
            HAS_P: tl.constexpr,
            SPLITS: tl.constexpr,
            MAX_CANDS: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            sp = tl.program_id(1)
            do_k = False
            kv = vocab
            if HAS_K:
                kv = tl.load(k_ptr + row).to(tl.int32)
                do_k = (kv > 0) & (kv < vocab)
            do_p = False
            if HAS_P:
                pv = tl.load(p_ptr + row).to(tl.float32)
                do_p = pv < 1.0
            if (not do_k) and (not do_p):
                return

            sp_offs = tl.arange(0, SPLITS)
            cm = tl.load(chunk_max_ptr + row * SPLITS + sp_offs)
            row_max = tl.max(cm, axis=0)
            neg_inf = -float("inf")
            if not (row_max > neg_inf):
                return
            if vocab <= MAX_CANDS:
                cutoff = neg_inf
            elif do_k:
                # Strided splits sample the entire vocab uniformly: the (k+1)-th largest split max
                # guarantees >= k+1 candidates (when k < n_finite) with tiny E[cnt] (~28 for k=20, S=64),
                # regardless of how peaked the top logits are.
                cm_s = tl.sort(cm)
                n_fin = tl.sum((cm > neg_inf).to(tl.int32), axis=0)
                rank_top = tl.minimum(kv + 1, n_fin)
                cut_idx = SPLITS - rank_top
                cutoff = tl.sum(tl.where(sp_offs == cut_idx, cm_s, 0.0), axis=0)
            else:
                min_cm = tl.min(tl.where(cm > neg_inf, cm, row_max), axis=0)
                cutoff = tl.maximum(row_max - 12.0, min_cm)

            row_ptr = logits_ptr + row * stride
            cand_row = cands_ptr + row * MAX_CANDS
            step = SPLITS * BLOCK

            for pos in range(sp * BLOCK, vocab, step):
                offs = pos + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                hit = valid & (x >= cutoff) & (x > neg_inf)
                n_hit = tl.sum(hit.to(tl.int32), axis=0)
                if n_hit > 0:
                    base = tl.atomic_add(cand_cnt_ptr + row, n_hit)
                    if base < MAX_CANDS:
                        x0 = tl.where(x == 0.0, 0.0, x)
                        bits = x0.to(tl.uint32, bitcast=True)
                        u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                        # Pack (u << 32) | idx; ascending tl.sort sorts by (value, idx)
                        packed = (u.to(tl.uint64) << 32) | offs.to(tl.uint64)
                        rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
                        dst = base + rank
                        tl.store(cand_row + dst, packed, mask=hit & (dst < MAX_CANDS))

        @triton.jit(do_not_specialize=["vocab"])
        def _resolve_cands_kernel(
            k_ptr,
            p_ptr,
            chunk_max_ptr,
            chunk_sum_ptr,
            cands_ptr,
            cand_cnt_ptr,
            thresh_k_ptr,
            thresh_p_ptr,
            tie_idx_ptr,
            fast_ok_ptr,
            vocab,
            HAS_K: tl.constexpr,
            HAS_P: tl.constexpr,
            SPLITS: tl.constexpr,
            MAX_CANDS: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            do_k = False
            k_val = vocab
            if HAS_K:
                k_val = tl.load(k_ptr + row).to(tl.int32)
                do_k = (k_val > 0) & (k_val < vocab)
            do_p = False
            p_val = 1.0
            if HAS_P:
                p_val = tl.load(p_ptr + row).to(tl.float32)
                do_p = p_val < 1.0
            if (not do_k) and (not do_p):
                tl.store(fast_ok_ptr + row, 2)  # nothing to mask
                return

            cnt = tl.load(cand_cnt_ptr + row)
            if cnt <= 0 or cnt > MAX_CANDS:
                return  # fast_ok stays 0 -> exact fallback
            if do_k and cnt < k_val:
                return

            sp_offs = tl.arange(0, SPLITS)
            cm = tl.load(chunk_max_ptr + row * SPLITS + sp_offs)
            cs = tl.load(chunk_sum_ptr + row * SPLITS + sp_offs)
            neg_inf = -float("inf")
            row_max = tl.max(cm, axis=0)
            if not (row_max > neg_inf):
                return
            full_sum_exp = tl.sum(tl.where(cm > neg_inf, cs * tl.exp(cm - row_max), 0.0), axis=0)

            ci = tl.arange(0, MAX_CANDS)
            valid = ci < cnt
            # Pad invalid slots with 0 so ascending sort places them at [0, MAX_CANDS - cnt)
            packed = tl.load(cands_ptr + row * MAX_CANDS + ci, mask=valid, other=0)
            s = tl.sort(packed)
            # Valid sorted candidates occupy [MAX_CANDS - cnt, MAX_CANDS) in ascending (u, idx) order!
            start = MAX_CANDS - cnt
            s_valid = ci >= start
            u_s = (s >> 32).to(tl.uint32)
            idx_s = (s & 0xFFFFFFFF).to(tl.int32)

            thresh_k_u = tl.zeros((), dtype=tl.uint32)
            if do_k:
                # k-th largest is at position MAX_CANDS - k_val.
                # Because cnt <= MAX_CANDS and gather collected EVERY element >= cutoff,
                # every element outside cands is strictly < cutoff <= min(cands) <= thresh_k_u,
                # so zero ties with thresh_k_u can exist outside cands.
                k_pos = MAX_CANDS - k_val
                thresh_k_u = tl.sum(tl.where(ci == k_pos, u_s, 0), axis=0).to(tl.uint32)

            if not do_p:
                tl.store(thresh_k_ptr + row, thresh_k_u)
                tl.store(thresh_p_ptr + row, 0)
                tl.store(tie_idx_ptr + row, -1)
                tl.store(fast_ok_ptr + row, 1)
                return

            # Decode sorted candidates to float32 for exact softmax cumsum
            bits = tl.where((u_s & 0x80000000) != 0, u_s ^ 0x80000000, u_s ^ 0xFFFFFFFF)
            x_s = bits.to(tl.float32, bitcast=True)
            active = s_valid & (u_s >= thresh_k_u)
            w_s = tl.where(active, tl.exp(x_s - row_max), 0.0)
            cand_sum_exp = tl.sum(w_s, axis=0)
            # If top-k was active, ALL surviving tokens are inside cands so denom == cand_sum_exp.
            # If top-k was inactive, true denom == full_sum_exp, and candidates must hold >= p * full_sum_exp!
            denom = tl.where(do_k, cand_sum_exp, full_sum_exp)
            if not (denom > 0.0):
                return
            need_mass = p_val * denom
            if (not do_k) and (cand_sum_exp < need_mass):
                return  # nucleus extends below cutoff -> exact fallback

            # Match apply_top_k_top_p_pytorch: drop ascending prefix with cumsum <= denom - need_mass
            # (equivalently keep smallest descending suffix with sum >= need_mass, always keeping last element).
            # Ascending cumsum from bottom of active elements (including omitted mass `denom - cand_sum_exp`):
            omitted_mass = tl.maximum(denom - cand_sum_exp, 0.0)
            asc_cum = omitted_mass + tl.cumsum(w_s, axis=0)
            drop_limit = denom - need_mass
            # Kept = active elements where asc_cum > drop_limit, plus ALWAYS index MAX_CANDS - 1 (argmax)
            keep_s = active & ((asc_cum > drop_limit) | (ci == MAX_CANDS - 1))
            first_keep = tl.min(tl.where(keep_s, ci, MAX_CANDS), axis=0)
            thresh_p_u = tl.sum(tl.where(ci == first_keep, u_s, 0), axis=0).to(tl.uint32)
            # Because ascending sort ordered ties at thresh_p_u by ascending idx_s, keeping idx >= tie_idx
            # reproduces the exact tie subset kept by PyTorch's ascending sort!
            tie_idx = tl.sum(tl.where(ci == first_keep, idx_s, 0), axis=0)

            tl.store(thresh_k_ptr + row, thresh_k_u)
            tl.store(thresh_p_ptr + row, thresh_p_u)
            tl.store(tie_idx_ptr + row, tie_idx)
            tl.store(fast_ok_ptr + row, 1)

        @triton.jit(do_not_specialize=["vocab", "stride"])
        def _apply_mask_splits_kernel(
            logits_ptr,
            stride,
            thresh_k_ptr,
            thresh_p_ptr,
            tie_idx_ptr,
            fast_ok_ptr,
            vocab,
            SPLITS: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            if tl.load(fast_ok_ptr + row) != 1:
                return
            sp = tl.program_id(1)
            tk = tl.load(thresh_k_ptr + row)
            tp = tl.load(thresh_p_ptr + row)
            tidx = tl.load(tie_idx_ptr + row)
            row_ptr = logits_ptr + row * stride
            neg_inf = -float("inf")
            step = SPLITS * BLOCK
            for pos in range(sp * BLOCK, vocab, step):
                offs = pos + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                x0 = tl.where(x == 0.0, 0.0, x)
                bits = x0.to(tl.uint32, bitcast=True)
                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                keep = u >= tk
                if tidx >= 0:
                    keep = keep & ((u > tp) | ((u == tp) & (offs >= tidx)))
                tl.store(row_ptr + offs, tl.where(keep, x, neg_inf), mask=valid)

        @triton.jit(do_not_specialize=["vocab", "stride"])
        def _topk_topp_fallback_kernel(
            logits_ptr,
            stride,
            k_ptr,
            p_ptr,
            fast_ok_ptr,
            vocab,
            HAS_K: tl.constexpr,
            HAS_P: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            if tl.load(fast_ok_ptr + row) != 0:
                return
            row_ptr = logits_ptr + row * stride

            do_k = False
            k_val = 0
            if HAS_K:
                k_val = tl.load(k_ptr + row).to(tl.int32)
                do_k = (k_val > 0) & (k_val < vocab)

            do_p = False
            p_val = 1.0
            if HAS_P:
                p_val = tl.load(p_ptr + row).to(tl.float32)
                do_p = p_val < 1.0

            if (not do_k) and (not do_p):
                return

            bins_idx = tl.arange(0, 16)
            neg_inf = -float("inf")
            u_neg_inf = tl.full((), 0x007FFFFF, dtype=tl.uint32)
            thresh_k_u = tl.zeros((), dtype=tl.uint32)

            if do_k:
                prefix = tl.zeros((), dtype=tl.uint32)
                rem_k = k_val
                prev_cnt = vocab
                done_k = False
                for step in range(8):
                    if not done_k:
                        shift = 28 - step * 4
                        hi_mask = tl.where(
                            step == 0,
                            tl.zeros((), dtype=tl.uint32),
                            (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (shift + 4).to(tl.uint32)),
                        )
                        if prev_cnt == 1:
                            found_u = tl.zeros((), dtype=tl.uint32)
                            for start in range(0, vocab, BLOCK):
                                offs = start + tl.arange(0, BLOCK)
                                valid = offs < vocab
                                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                                x = tl.where(x == 0.0, 0.0, x)
                                bits = x.to(tl.uint32, bitcast=True)
                                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                                match = valid & ((u & hi_mask) == prefix)
                                found_u = tl.maximum(found_u, tl.max(tl.where(match, u, 0), axis=0))
                            prefix = found_u
                            done_k = True
                        else:
                            counts = tl.zeros((16,), dtype=tl.int32)
                            for start in range(0, vocab, BLOCK):
                                offs = start + tl.arange(0, BLOCK)
                                valid = offs < vocab
                                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                                x = tl.where(x == 0.0, 0.0, x)
                                bits = x.to(tl.uint32, bitcast=True)
                                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                                match = valid & ((u & hi_mask) == prefix)
                                nib = ((u >> shift.to(tl.uint32)) & 0xF).to(tl.int32)
                                counts += tl.histogram(nib, 16, mask=match)
                            total_c = tl.sum(counts, axis=0)
                            inc_c = tl.cumsum(counts, axis=0)
                            strictly_above = total_c - inc_c
                            at_or_above = strictly_above + counts
                            is_cut = (counts > 0) & (strictly_above < rem_k) & (at_or_above >= rem_k)
                            chosen_b = tl.sum(tl.where(is_cut, bins_idx, 0), axis=0).to(tl.uint32)
                            above_c = tl.sum(tl.where(is_cut, strictly_above, 0), axis=0)
                            prev_cnt = tl.sum(tl.where(is_cut, counts, 0), axis=0)
                            prefix = prefix | (chosen_b << shift.to(tl.uint32))
                            rem_k = rem_k - above_c
                thresh_k_u = prefix

            if not do_p:
                for start in range(0, vocab, BLOCK):
                    offs = start + tl.arange(0, BLOCK)
                    valid = offs < vocab
                    x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                    x0 = tl.where(x == 0.0, 0.0, x)
                    bits = x0.to(tl.uint32, bitcast=True)
                    u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                    tl.store(row_ptr + offs, tl.where(u >= thresh_k_u, x, neg_inf), mask=valid)
                return

            row_max = tl.full((), neg_inf, dtype=tl.float32)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                x0 = tl.where(x == 0.0, 0.0, x)
                bits = x0.to(tl.uint32, bitcast=True)
                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                row_max = tl.maximum(row_max, tl.max(tl.where(valid & (u >= thresh_k_u), x, neg_inf), axis=0))

            if not (row_max > neg_inf):
                if do_k:
                    for start in range(0, vocab, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        tl.store(row_ptr + offs, tl.full((BLOCK,), neg_inf, dtype=tl.float32), mask=offs < vocab)
                return

            sum_exp = tl.zeros((), dtype=tl.float32)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                x0 = tl.where(x == 0.0, 0.0, x)
                bits = x0.to(tl.uint32, bitcast=True)
                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                ok = valid & (u >= thresh_k_u) & (u > u_neg_inf)
                sum_exp += tl.sum(tl.where(ok, tl.exp(x - row_max), 0.0), axis=0)

            need_mass = p_val * sum_exp
            prefix = tl.zeros((), dtype=tl.uint32)
            kept_above_m = tl.zeros((), dtype=tl.float32)
            kept_above_c = tl.zeros((), dtype=tl.int32)
            prev_cnt = vocab
            done_p = False

            for step in range(8):
                if not done_p:
                    shift = 28 - step * 4
                    hi_mask = tl.where(
                        step == 0,
                        tl.zeros((), dtype=tl.uint32),
                        (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (shift + 4).to(tl.uint32)),
                    )
                    if prev_cnt == 1:
                        found_u = tl.zeros((), dtype=tl.uint32)
                        for start in range(0, vocab, BLOCK):
                            offs = start + tl.arange(0, BLOCK)
                            valid = offs < vocab
                            x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                            x0 = tl.where(x == 0.0, 0.0, x)
                            bits = x0.to(tl.uint32, bitcast=True)
                            u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                            match = valid & (u >= thresh_k_u) & (u > u_neg_inf) & ((u & hi_mask) == prefix)
                            found_u = tl.maximum(found_u, tl.max(tl.where(match, u, 0), axis=0))
                        prefix = found_u
                        done_p = True
                    else:
                        masses = tl.zeros((16,), dtype=tl.float32)
                        counts = tl.zeros((16,), dtype=tl.int32)
                        for start in range(0, vocab, BLOCK):
                            offs = start + tl.arange(0, BLOCK)
                            valid = offs < vocab
                            x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                            x0 = tl.where(x == 0.0, 0.0, x)
                            bits = x0.to(tl.uint32, bitcast=True)
                            u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                            match = valid & (u >= thresh_k_u) & (u > u_neg_inf) & ((u & hi_mask) == prefix)
                            if tl.sum(match.to(tl.int32), axis=0) > 0:
                                nib = ((u >> shift.to(tl.uint32)) & 0xF).to(tl.int32)
                                counts += tl.histogram(nib, 16, mask=match)
                                w = tl.where(match, tl.exp(x - row_max), 0.0)
                                masses += tl.sum(
                                    tl.where(match[:, None] & (nib[:, None] == bins_idx[None, :]), w[:, None], 0.0),
                                    axis=0,
                                )
                        total_m = tl.sum(masses, axis=0)
                        inc_m = tl.cumsum(masses, axis=0)
                        strictly_above_m = tl.maximum(total_m - inc_m, 0.0)
                        at_or_above_m = strictly_above_m + masses
                        total_c = tl.sum(counts, axis=0)
                        inc_c = tl.cumsum(counts, axis=0)
                        strictly_above_c = total_c - inc_c

                        rem_m = need_mass - kept_above_m
                        is_cut = (counts > 0) & (strictly_above_m < rem_m) & (at_or_above_m >= rem_m)
                        has_cut = tl.sum(is_cut.to(tl.int32), axis=0) > 0
                        if has_cut:
                            chosen_b_i = tl.max(tl.where(is_cut, bins_idx, -1), axis=0)
                        elif rem_m <= 0.0:
                            chosen_b_i = tl.max(tl.where(counts > 0, bins_idx, -1), axis=0)
                        else:
                            chosen_b_i = tl.min(tl.where(counts > 0, bins_idx, 16), axis=0)
                        chosen_b_i = tl.maximum(tl.minimum(chosen_b_i, 15), 0)
                        sel = bins_idx == chosen_b_i
                        kept_above_m += tl.sum(tl.where(sel, strictly_above_m, 0.0), axis=0)
                        kept_above_c += tl.sum(tl.where(sel, strictly_above_c, 0), axis=0)
                        prev_cnt = tl.sum(tl.where(sel, counts, 0), axis=0)
                        prefix = prefix | (chosen_b_i.to(tl.uint32) << shift.to(tl.uint32))

            thresh_p_u = prefix
            p_bits = tl.where((thresh_p_u & 0x80000000) != 0, thresh_p_u ^ 0x80000000, thresh_p_u ^ 0xFFFFFFFF)
            thresh_p_f = p_bits.to(tl.float32, bitcast=True)
            elem_m = tl.exp(thresh_p_f - row_max)
            rem_m_final = need_mass - kept_above_m
            if kept_above_c == 0:
                need_ties = tl.where(
                    elem_m > 0.0,
                    tl.maximum(1, tl.ceil(tl.maximum(rem_m_final, 0.0) / elem_m).to(tl.int32)),
                    1,
                )
            elif rem_m_final > 0.0:
                need_ties = tl.where(
                    elem_m > 0.0,
                    tl.maximum(1, tl.ceil(rem_m_final / elem_m).to(tl.int32)),
                    1,
                )
            else:
                need_ties = 0

            ties_seen = tl.zeros((), dtype=tl.int32)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                valid = offs < vocab
                x = tl.load(row_ptr + offs, mask=valid, other=neg_inf)
                x0 = tl.where(x == 0.0, 0.0, x)
                bits = x0.to(tl.uint32, bitcast=True)
                u = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
                is_tie = valid & (u == thresh_p_u) & (u >= thresh_k_u) & (u > u_neg_inf)
                tie_rank = ties_seen + tl.cumsum(is_tie.to(tl.int32), axis=0) - 1
                ties_seen += tl.sum(is_tie.to(tl.int32), axis=0)
                keep = (u >= thresh_k_u) & (u > u_neg_inf) & ((u > thresh_p_u) | (is_tie & (tie_rank < need_ties)))
                tl.store(row_ptr + offs, tl.where(keep, x, neg_inf), mask=valid)

        @triton.jit(do_not_specialize=["n"])
        def _sort_nonneg_i32_kernel(src_ptr, vals_ptr, perm_ptr, n, NP2: tl.constexpr):
            i = tl.arange(0, NP2)
            mask = i < n
            v = tl.load(src_ptr + i, mask=mask, other=0x7FFFFFFF).to(tl.uint64)
            packed = (v << 32) | i.to(tl.uint64)
            s = tl.sort(packed)
            tl.store(vals_ptr + i, (s >> 32).to(tl.int32), mask=mask)
            tl.store(perm_ptr + i, (s & 0xFFFFFFFF).to(tl.int64), mask=mask)

        _KERNELS = (
            triton,
            _scan_splits_kernel,
            _gather_cands_kernel,
            _resolve_cands_kernel,
            _apply_mask_splits_kernel,
            _topk_topp_fallback_kernel,
            _sort_nonneg_i32_kernel,
        )
    return _KERNELS


def apply_top_k_top_p_rdna4(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """In-place top-k and/or top-p masking on `[rows, vocab]` fp32 CUDA logits without `torch.sort`."""
    if (k is None and p is None) or logits.shape[0] == 0:
        return logits
    if not logits.is_cuda or logits.dtype != torch.float32 or logits.ndim != 2:
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        return apply_top_k_top_p_pytorch(logits, k, p, allow_cpu_sync=not logits.is_cuda)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    rows, vocab = logits.shape
    has_k = k is not None
    has_p = p is not None
    k_buf = k.to(torch.int32).contiguous() if has_k else logits
    p_buf = p.to(torch.float32).contiguous() if has_p else logits
    _, scan_k, gather_k, resolve_k, mask_k, fb_k, _ = _get_kernels()
    ws = _get_ws(logits.device, rows)
    stride = logits.stride(0)

    scan_k[(rows, _SPLITS)](
        logits, stride, ws["chunk_max"], ws["chunk_sum"], ws["cand_cnt"], ws["fast_ok"],
        vocab, SPLITS=_SPLITS, BLOCK=512, num_warps=4,
    )
    gather_k[(rows, _SPLITS)](
        logits, stride, k_buf, p_buf, ws["chunk_max"], ws["cands"], ws["cand_cnt"],
        vocab, HAS_K=has_k, HAS_P=has_p, SPLITS=_SPLITS, MAX_CANDS=_MAX_CANDS, BLOCK=512, num_warps=4,
    )
    resolve_k[(rows,)](
        k_buf, p_buf, ws["chunk_max"], ws["chunk_sum"], ws["cands"], ws["cand_cnt"],
        ws["thresh_k"], ws["thresh_p"], ws["tie_idx"], ws["fast_ok"],
        vocab, HAS_K=has_k, HAS_P=has_p, SPLITS=_SPLITS, MAX_CANDS=_MAX_CANDS, num_warps=4,
    )
    mask_k[(rows, _SPLITS)](
        logits, stride, ws["thresh_k"], ws["thresh_p"], ws["tie_idx"], ws["fast_ok"],
        vocab, SPLITS=_SPLITS, BLOCK=512, num_warps=4,
    )
    fb_k[(rows,)](
        logits, stride, k_buf, p_buf, ws["fast_ok"],
        vocab, HAS_K=has_k, HAS_P=has_p, BLOCK=512, num_warps=8,
    )
    return logits


def sort_nonneg_i32_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable ascending sort of 1-D non-negative int32 CUDA tensor (N <= 4096) without `torch.sort`."""
    n = int(x.numel())
    if not x.is_cuda or x.dtype != torch.int32 or x.ndim != 1 or n > 4096:
        return torch.sort(x)
    x = x.contiguous()
    vals = torch.empty_like(x)
    perm = torch.empty(n, dtype=torch.int64, device=x.device)
    if n == 0:
        return vals, perm
    # Minimum NP2=256 covers up to 255 blocks (~550k tokens at 2176 tok/blk) with one compiled variant.
    np2 = max(256, 1 << (n - 1).bit_length())
    _, _, _, _, _, _, sort_k = _get_kernels()
    sort_k[(1,)](x, vals, perm, n, NP2=np2, num_warps=4)
    return vals, perm


def install() -> None:
    """Install RDNA4 Triton top-k/top-p sampler and HiSparse block-id sort."""
    try:
        from vllm.platforms import current_platform
    except Exception:  # noqa: BLE001
        return
    if not current_platform.is_rocm():
        return

    if os.environ.get(ENV, "1") != "0":
        try:
            from vllm.v1.sample.ops import topk_topp_triton as ttt
        except Exception as e:  # noqa: BLE001
            logger.debug("exl3rocm: %s: topk_topp_triton unavailable (%s)", ENV, e)
        else:
            if not getattr(ttt, "_exl3_rdna4_topk", False) and not ttt._supported_device():
                orig_supported = ttt.is_supported

                def is_supported(vocab_size: int) -> bool:
                    return vocab_size > 1

                def apply_triton(logits, k, p):
                    return apply_top_k_top_p_rdna4(logits, k, p)

                def reserve_workspace(device, rows, vocab):
                    _get_ws(device, rows)

                def register_warmups():
                    return None

                ttt._exl3_orig_is_supported = orig_supported
                ttt.is_supported = is_supported
                ttt.apply_top_k_top_p_triton = apply_triton
                ttt.reserve_workspace = reserve_workspace
                ttt.register_warmups = register_warmups
                ttt._exl3_rdna4_topk = True
                logger.info("exl3rocm: %s=1: RDNA4 Triton top-k/top-p sampler enabled (avoids ~64 MiB torch.sort "
                            "code object; %s=0 to disable)", ENV, ENV)

    if os.environ.get(SORT_ENV, "1") != "0":
        try:
            from vllm.v1.hisparse import runtime as hs_rt
        except Exception as e:  # noqa: BLE001
            logger.debug("exl3rocm: %s: hisparse.runtime unavailable (%s)", SORT_ENV, e)
        else:
            if not getattr(hs_rt.hisparse_prefill_staging_remap, "_exl3_triton_sort", False):
                def hisparse_prefill_staging_remap(block_table: torch.Tensor, block_size: int):
                    block_ids = torch.cat((
                        torch.zeros(1, dtype=torch.int32, device=block_table.device),
                        block_table.flatten().clamp(min=0).to(torch.int32),
                    ))
                    sorted_ids, permutation = sort_nonneg_i32_triton(block_ids)
                    is_new = torch.cat((
                        torch.ones(1, dtype=torch.bool, device=block_table.device),
                        sorted_ids[1:] != sorted_ids[:-1],
                    ))
                    compact_sorted = torch.cumsum(is_new, dim=0, dtype=torch.int32) - 1
                    inverse = torch.empty_like(compact_sorted)
                    inverse.scatter_(0, permutation, compact_sorted)

                    unique_ids = torch.full_like(sorted_ids, -1)
                    unique_ids.scatter_(0, compact_sorted, sorted_ids)
                    valid = torch.arange(sorted_ids.numel(), device=block_table.device) <= compact_sorted[-1]
                    unique_ids = torch.where(valid, unique_ids, -1)
                    new_bt = inverse[1:].view_as(block_table)
                    offsets = torch.arange(block_size, dtype=torch.int32, device=block_table.device)
                    row_ids = torch.where(
                        valid[:, None],
                        unique_ids[:, None] * block_size + offsets,
                        -1,
                    ).view(1, -1)
                    return new_bt, row_ids

                hisparse_prefill_staging_remap._exl3_triton_sort = True
                hs_rt.hisparse_prefill_staging_remap = hisparse_prefill_staging_remap
                logger.info("exl3rocm: %s=1: HiSparse prefill staging remap uses Triton sort (%s=0 to disable)",
                            SORT_ENV, SORT_ENV)
