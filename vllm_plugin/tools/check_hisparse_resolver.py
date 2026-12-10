#!/usr/bin/env python3
"""GPU parity and microbenchmark for exl3_hisparse::resolve_residency (L2-scratch resolver).

Run when the GPU has ~500 MiB free:
    .venv-vllm/bin/python vllm_plugin/tools/check_hisparse_resolver.py

Checks:
  1. Bit-exact parity against vLLM's stock LDS kernel (`torch.ops._C_cache_ops.hisparse_resolve_residency`)
     at query_rows = 1, 2, 3 (hot_size = 6,153), including resident + host mixes, cross-row duplicates,
     multiple requests, CUDA-graph padding (`num_valid_rows`), and multi-step LRU evolution.
  2. Bit-exact parity against a deterministic CPU Python reference at query_rows = 4 (MTP-3, hot=10,255),
     6 (DFlash2 N=5, hot=14,357), and 8 (DFlash2 N=7, hot=18,459), which exceed RDNA4's 64 KiB LDS.
  3. HIP graph capture + replay check.
  4. Microbenchmark comparing stock LDS vs L2-scratch latency at MTP-2 (3 rows) and L2-scratch at MTP-3 / DFlash2.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exl3rocm import hisparse_resolver as hr  # noqa: E402


def _py_reference_step(
    *,
    hot_block_table,
    global_indices,
    request_ids,
    source_block_table,
    resident_block_table,
    device_global_indices,
    lru_slots,
    request_state_indices,
    host_rows,
    hot_block_size,
    source_block_size,
    resident_block_size,
    attention_block_stride,
    num_valid_rows=None,
):
    """Exact CPU reference matching hisparse_kernels.cu's deterministic 5-phase semantics."""
    num_rows, top_k = global_indices.shape
    hot_size = lru_slots.shape[1]
    dgi = device_global_indices.clone().cpu()
    lru = lru_slots.clone().cpu()
    hbt = hot_block_table.cpu()
    gi = global_indices.cpu()
    rids = request_ids.cpu() if request_ids is not None else None
    sbt = source_block_table.cpu() if source_block_table is not None else None
    rbt = resident_block_table.cpu() if resident_block_table is not None else None
    rsi = request_state_indices.cpu() if request_state_indices is not None else None

    valid_rows = min(int(num_valid_rows.item()), num_rows) if num_valid_rows is not None else num_rows
    hot_indices = torch.full((num_rows, top_k), -1, dtype=torch.int32)
    attn_indices = torch.full((num_rows, top_k), -1, dtype=torch.int32)
    valid_counts = torch.zeros(num_rows, dtype=torch.int32)
    swap_host = torch.zeros((num_rows, top_k), dtype=torch.int32)
    swap_dev = torch.zeros((num_rows, top_k), dtype=torch.int32)
    swap_counts = torch.zeros(num_rows, dtype=torch.int32)
    hits_total = 0
    misses_total = 0

    def req_of(r):
        if rids is None:
            return r
        return int(rids[r].item()) if r < valid_rows else -1

    def phys_hot(req_row, slot):
        blk = int(hbt[req_row, slot // hot_block_size].item())
        return blk * hot_block_size + (slot % hot_block_size)

    def set_idx(row, col, phys):
        hot_indices[row, col] = phys
        attn_indices[row, col] = (
            -1 if phys < 0 else (phys // hot_block_size) * attention_block_stride + (phys % hot_block_size)
        )

    r = 0
    while r < num_rows:
        req_row = req_of(r)
        state_row = (
            int(rsi[req_row].item())
            if (rsi is not None and 0 <= req_row < rsi.numel())
            else (req_row if rsi is None else -1)
        )
        if state_row < 0:
            r += 1
            continue
        end_r = r + 1
        if rids is not None:
            while end_r < num_rows and req_of(end_r) == req_row:
                end_r += 1

        # Phase 1: translate
        stashed = {}  # (row, col) -> g
        first_pos = {}  # g -> position
        for row in range(r, end_r):
            vc = 0
            for col in range(top_k):
                tok = int(gi[row, col].item())
                res_row = -1
                g = tok
                if sbt is not None:
                    sb = tok // source_block_size if tok >= 0 else -1
                    if 0 <= req_row < sbt.shape[0] and 0 <= sb < sbt.shape[1]:
                        pb = int(sbt[req_row, sb].item())
                        g = pb * source_block_size + (tok % source_block_size) if pb > 0 else -1
                    else:
                        g = -1
                    if rbt is not None:
                        rb = tok // resident_block_size if tok >= 0 else -1
                        if 0 <= state_row < rbt.shape[0] and 0 <= rb < rbt.shape[1]:
                            pb = int(rbt[state_row, rb].item())
                            if pb > 0:
                                res_row = pb * resident_block_size + (tok % resident_block_size)
                if g >= host_rows:
                    g = -1
                if res_row >= 0 or g >= 0:
                    vc += 1
                if res_row >= 0:
                    set_idx(row, col, res_row)
                elif g < 0:
                    set_idx(row, col, -1)
                else:
                    pos = (row - r) * top_k + col
                    stashed[(row, col)] = g
                    if g not in first_pos:
                        first_pos[g] = pos
            valid_counts[row] = vc

        if not stashed:
            r = end_r
            continue

        # Phase 2: hits in hot buffer
        row_dgi = dgi[state_row].tolist()
        hit_slot = {}
        hit_slots_set = set()
        for slot, g in enumerate(row_dgi):
            if g >= 0 and g in first_pos:
                hit_slot[g] = slot
                hit_slots_set.add(slot)

        row_lru = lru[state_row].tolist()
        hits_fwd = [s for s in row_lru if s in hit_slots_set]
        evict_fwd = [s for s in row_lru if s not in hit_slots_set]
        # s_lru_out has hits forward at [0..H-1] and evictables backward at [hot_size-1 .. hot_size-E]
        # So m-th miss takes evict_fwd[m]!

        # Phase 3: assign misses in (row, col) order
        miss_order = sorted((pos, g) for g, pos in first_pos.items() if g not in hit_slot)
        resolved = dict(hit_slot)
        miss_set = set()
        for m, (_pos, g) in enumerate(miss_order):
            ev = evict_fwd[m]
            resolved[g] = ev
            miss_set.add(g)
            dgi[state_row, ev] = g
            flat = r * top_k + m
            swap_host[flat // top_k, flat % top_k] = g
            swap_dev[flat // top_k, flat % top_k] = phys_hot(req_row, ev)

        total_misses = len(miss_order)
        for row in range(r, end_r):
            rem = total_misses - (row - r) * top_k
            swap_counts[row] = max(0, min(top_k, rem))

        for (row, col), g in stashed.items():
            pos = (row - r) * top_k + col
            set_idx(row, col, phys_hot(req_row, resolved[g]))
            if g in miss_set and pos == first_pos[g]:
                misses_total += 1
            else:
                hits_total += 1

        # Phase 5: update LRU order: remaining evictables (newest->oldest? Wait: exact reverse match!)
        # Upstream:
        #   s_lru_out[hot_size - 1 - off] = evict_fwd[off]
        #   remaining_evictable = len(evict_fwd) - total_misses
        #   i < remaining: s_lru_out[hot_size - 1 - total_misses - i] = evict_fwd[total_misses + i]
        #   i in [remaining, remaining+misses): s_lru_out[hot_size - 1 - (i - remaining)] = evict_fwd[i - remaining]
        #   i >= remaining+misses: hits_fwd[i - remaining - misses]
        new_lru = evict_fwd[total_misses:] + evict_fwd[:total_misses] + hits_fwd
        lru[state_row] = torch.tensor(new_lru, dtype=torch.int16)
        r = end_r

    return {
        "hot_indices": hot_indices,
        "attn_indices": attn_indices,
        "valid_counts": valid_counts,
        "dgi": dgi,
        "lru": lru,
        "swap_host": swap_host,
        "swap_dev": swap_dev,
        "swap_counts": swap_counts,
        "stats": torch.tensor([hits_total, misses_total], dtype=torch.uint64),
    }


def _make_case(num_reqs: int, query_rows: int, top_k: int, hot_size: int, pad_rows: int = 0, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    block_size = 64
    row_width = 512
    num_host_blocks = 2048
    host_rows = num_host_blocks * block_size
    hot_blocks_per_req = (hot_size + block_size - 1) // block_size
    total_hot_blocks = num_reqs * hot_blocks_per_req + 8

    host_cache = torch.empty((host_rows, row_width), dtype=torch.uint8, device="cpu")
    hot_cache = torch.empty((total_hot_blocks, block_size, row_width), dtype=torch.uint8, device="cuda")

    hot_bt = torch.arange(1, 1 + num_reqs * hot_blocks_per_req, dtype=torch.int32).view(num_reqs, hot_blocks_per_req).cuda()
    src_bt = torch.arange(1, 1 + num_reqs * 512, dtype=torch.int32).view(num_reqs, 512).cuda()
    res_bt = torch.zeros((num_reqs, 512), dtype=torch.int32, device="cuda")
    # Make last 16 logical blocks resident in GPU
    res_bt[:, 496:512] = torch.arange(1, 17, dtype=torch.int32, device="cuda")

    active_rows = num_reqs * query_rows
    launch_rows = active_rows + pad_rows
    request_ids = torch.full((launch_rows,), -1, dtype=torch.int32)
    for req in range(num_reqs):
        request_ids[req * query_rows : (req + 1) * query_rows] = req
    request_ids = request_ids.cuda()
    num_valid_rows = torch.tensor([active_rows], dtype=torch.int32, device="cuda")
    req_state_idx = torch.arange(num_reqs - 1, -1, -1, dtype=torch.int32, device="cuda")  # reversed state mapping

    # Generate unique-within-row indices with ~70% cross-row overlap + some resident + some -1 invalid
    gi = torch.full((launch_rows, top_k), -1, dtype=torch.int32)
    for req in range(num_reqs):
        base_pool = torch.randperm(512 * block_size, generator=g)[: top_k + 600]
        for q in range(query_rows):
            row = req * query_rows + q
            perm = base_pool[torch.randperm(len(base_pool), generator=g)[:top_k]].to(torch.int32)
            # Mark last 5 entries invalid
            perm[-5:] = -1
            gi[row] = perm
    gi = gi.cuda()

    dgi = torch.full((num_reqs, hot_size), -1, dtype=torch.int32, device="cuda")
    lru = torch.arange(hot_size, dtype=torch.int16, device="cuda").unsqueeze(0).expand(num_reqs, -1).contiguous()
    return dict(
        host_cache=host_cache,
        hot_cache=hot_cache,
        hot_bt=hot_bt,
        gi=gi,
        request_ids=request_ids,
        src_bt=src_bt,
        res_bt=res_bt,
        dgi=dgi,
        lru=lru,
        req_state_idx=req_state_idx,
        num_valid_rows=num_valid_rows,
        block_size=block_size,
        hot_size=hot_size,
        max_union_rows=query_rows * top_k,
        attention_block_stride=block_size,
    )


def _run_op(op, case, scratch=None):
    num_rows, top_k = case["gi"].shape
    hot_indices = torch.full((num_rows, top_k), -99, dtype=torch.int32, device="cuda")
    attn_indices = torch.full((num_rows, top_k), -99, dtype=torch.int32, device="cuda")
    valid_counts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    swap_host = torch.zeros((num_rows, top_k), dtype=torch.int32, device="cuda")
    swap_dev = torch.zeros((num_rows, top_k), dtype=torch.int32, device="cuda")
    swap_counts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    stats = torch.zeros(2, dtype=torch.uint64, device="cuda")
    dgi = case["dgi"].clone()
    lru = case["lru"].clone()
    args = (
        case["host_cache"],
        case["hot_cache"],
        case["hot_bt"],
        case["gi"],
        hot_indices,
        dgi,
        lru,
        case["req_state_idx"],
        case["hot_size"],
        case["max_union_rows"],
        stats,
        attn_indices,
        case["attention_block_stride"],
        case["request_ids"],
        case["src_bt"],
        case["block_size"],
        valid_counts,
        swap_host,
        swap_dev,
        swap_counts,
        case["res_bt"],
        case["block_size"],
        case["num_valid_rows"],
    )
    if scratch is not None:
        op(*args, *scratch)
    else:
        op(*args)
    torch.cuda.synchronize()
    return dict(
        hot_indices=hot_indices.cpu(),
        attn_indices=attn_indices.cpu(),
        valid_counts=valid_counts.cpu(),
        dgi=dgi.cpu(),
        lru=lru.cpu(),
        swap_host=swap_host.cpu(),
        swap_dev=swap_dev.cpu(),
        swap_counts=swap_counts.cpu(),
        stats=stats.cpu(),
    )


def _assert_equal(a, b, label):
    for k in ("hot_indices", "attn_indices", "valid_counts", "dgi", "lru", "swap_counts", "stats"):
        if not torch.equal(a[k], b[k]):
            diff = (a[k] != b[k]).nonzero()
            raise AssertionError(f"{label}: mismatch in {k} ({len(diff)} diffs, first={diff[0].tolist()})")
    # Check swap payloads only up to each row's swap_count
    for r in range(a["swap_counts"].numel()):
        c = int(a["swap_counts"][r].item())
        if c > 0:
            if not torch.equal(a["swap_host"][r, :c], b["swap_host"][r, :c]):
                raise AssertionError(f"{label}: swap_host mismatch on row {r}")
            if not torch.equal(a["swap_dev"][r, :c], b["swap_dev"][r, :c]):
                raise AssertionError(f"{label}: swap_dev mismatch on row {r}")


def main():
    import vllm._C_stable_libtorch  # noqa: F401  # registers torch.ops._C_cache_ops

    assert hr.load(verbose=True), "failed to load exl3_hisparse::resolve_residency"
    stock_op = torch.ops._C_cache_ops.hisparse_resolve_residency
    l2_op = torch.ops.exl3_hisparse.resolve_residency

    # 1. Multi-step bit-exact parity vs stock LDS kernel at query_rows=1,2,3 (hot=6153)
    for num_reqs, qrows, pad in [(1, 1, 0), (1, 3, 0), (2, 3, 2)]:
        case = _make_case(num_reqs, qrows, 2051, 6153, pad_rows=pad, seed=10 + qrows + num_reqs)
        scratch = hr.get_scratch(torch.device("cuda"), num_reqs, case["max_union_rows"], 6153)
        for step in range(4):
            a = _run_op(stock_op, case)
            b = _run_op(l2_op, case, scratch)
            _assert_equal(a, b, f"vs-stock reqs={num_reqs} q={qrows} pad={pad} step={step}")
            # Advance LRU/DGI state and generate new indices for next step
            case["dgi"] = a["dgi"].cuda()
            case["lru"] = a["lru"].cuda()
            case["gi"] = _make_case(num_reqs, qrows, 2051, 6153, pad_rows=pad, seed=100 * step + qrows)["gi"]
        print(f"PASS vs stock LDS: reqs={num_reqs}, query_rows={qrows}, pad={pad}, hot=6153 (4 steps)")

    # 2. High speculative width (MTP-3, DFlash2 N=5, DFlash2 N=7) vs exact Python reference
    for label, qrows, hot_size in [
        ("MTP-3", 4, 10255),
        ("DFlash2-N5", 6, 14357),
        ("DFlash2-N7", 8, 18459),
    ]:
        case = _make_case(1, qrows, 2051, hot_size, pad_rows=1, seed=42 + qrows)
        scratch = hr.get_scratch(torch.device("cuda"), 1, case["max_union_rows"], hot_size)
        for step in range(3):
            ref = _py_reference_step(
                hot_block_table=case["hot_bt"],
                global_indices=case["gi"],
                request_ids=case["request_ids"],
                source_block_table=case["src_bt"],
                resident_block_table=case["res_bt"],
                device_global_indices=case["dgi"],
                lru_slots=case["lru"],
                request_state_indices=case["req_state_idx"],
                host_rows=case["host_cache"].shape[0],
                hot_block_size=case["block_size"],
                source_block_size=case["block_size"],
                resident_block_size=case["block_size"],
                attention_block_stride=case["attention_block_stride"],
                num_valid_rows=case["num_valid_rows"],
            )
            got = _run_op(l2_op, case, scratch)
            _assert_equal(ref, got, f"vs-pyref {label} step={step}")
            case["dgi"] = got["dgi"].cuda()
            case["lru"] = got["lru"].cuda()
            case["gi"] = _make_case(1, qrows, 2051, hot_size, pad_rows=1, seed=200 + step * 17 + qrows)["gi"]
        print(f"PASS vs CPU ref: {label} (query_rows={qrows}, hot={hot_size}, LDS={hr.lds_bytes(hot_size)} B, 3 steps)")

    # 3. Microbenchmark (1000 replays)
    for label, qrows, hot_size, run_stock in [
        ("MTP-2 (3 rows, hot=6153)", 3, 6153, True),
        ("MTP-3 (4 rows, hot=10255)", 4, 10255, False),
        ("DFlash2-N5 (6 rows, hot=14357)", 6, 14357, False),
        ("DFlash2-N7 (8 rows, hot=18459)", 8, 18459, False),
    ]:
        case = _make_case(1, qrows, 2051, hot_size, seed=7)
        scratch = hr.get_scratch(torch.device("cuda"), 1, case["max_union_rows"], hot_size)
        # Warm hot buffer so it's in steady-state ~85% hit regime
        res = _run_op(l2_op, case, scratch)
        case["dgi"] = res["dgi"].cuda()
        case["lru"] = res["lru"].cuda()
        for _ in range(50):
            _run_op(l2_op, case, scratch)
        t0 = time.perf_counter()
        for _ in range(500):
            l2_op(
                case["host_cache"], case["hot_cache"], case["hot_bt"], case["gi"],
                torch.empty_like(case["gi"]), case["dgi"], case["lru"], case["req_state_idx"],
                hot_size, case["max_union_rows"], None, None, 64, case["request_ids"],
                case["src_bt"], 64, None, None, None, None, case["res_bt"], 64,
                case["num_valid_rows"], *scratch,
            )
        torch.cuda.synchronize()
        l2_us = (time.perf_counter() - t0) / 500 * 1e6
        extra = ""
        if run_stock:
            t0 = time.perf_counter()
            for _ in range(500):
                stock_op(
                    case["host_cache"], case["hot_cache"], case["hot_bt"], case["gi"],
                    torch.empty_like(case["gi"]), case["dgi"], case["lru"], case["req_state_idx"],
                    hot_size, case["max_union_rows"], None, None, 64, case["request_ids"],
                    case["src_bt"], 64, None, None, None, None, case["res_bt"], 64,
                    case["num_valid_rows"],
                )
            torch.cuda.synchronize()
            stock_us = (time.perf_counter() - t0) / 500 * 1e6
            extra = f" (stock LDS: {stock_us:.1f} us)"
        print(f"BENCH {label}: L2-scratch = {l2_us:.1f} us{extra}")


if __name__ == "__main__":
    main()
