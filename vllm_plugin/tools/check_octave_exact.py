"""GPU check of exl3_octave.decode_sparse_ring against vLLM's stock RDNA4 Octave sparse kernel.

1. Rows read from the slots they were written to: the ring kernel (exact rows from the per-request ring) must
   match the stock kernel (exact rows from slot-tagged tables).
2. The same rows copied to other places (as HiSparse's hot buffer does), read through physical indices with
   their logical positions: the ring kernel must still match (1); the stock kernel there can only run
   without exact rows.
3. Without positions both kernels must agree (no exact rows).

Small (< 100 MiB VRAM); run it while no other GPU job is active:
    .venv-vllm/bin/python vllm_plugin/tools/check_octave_exact.py
"""

import sys

import torch

from vllm.v1.attention.ops import rocm_octave
from vllm.v1.attention.ops.rocm_octave_rdna4.hip import get_geometry_engine

from exl3rocm import octave_exact
from exl3rocm.hisparse_qsa import _ExactRing

D, KVH, H, PAGE = 256, 2, 16, 64
ROPE = 64  # Qwen4-35B-A3B: partial_rotary_factor 0.25 of head_dim 256
TOPK = 2051


def main(cache_dtype: str = "octave_k3v4") -> int:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    rocm_octave.register_rope_dim(D, ROPE)
    eng = get_geometry_engine(D, ROPE, arch)
    lay = eng.layout(cache_dtype)
    signs = rocm_octave.sign_bits(lay.head_size).to(dev)
    if not octave_exact.load(verbose=True):
        print("exl3_octave.decode_sparse_ring unavailable")
        return 1

    n = 3000
    pages = n // PAGE + 2
    cache = torch.zeros(pages, KVH, PAGE, lay.slot_bytes, dtype=torch.uint8, device=dev)
    table = torch.randperm(pages, device=dev).to(torch.int32).view(1, -1)
    pos = torch.arange(n, device=dev)
    slots = (table[0, pos // PAGE].long() * PAGE + pos % PAGE).contiguous()
    k = torch.randn(n, KVH, D, device=dev, dtype=torch.float16)
    v = torch.randn(n, KVH, D, device=dev, dtype=torch.float16)
    eng.store(k, v, cache, slots, signs, cache_dtype)

    def tab(entries):
        return (torch.zeros(entries, KVH, 2 * D, dtype=torch.float16, device=dev),
                torch.full((entries,), -1, dtype=torch.int32, device=dev),
                torch.zeros(entries, dtype=torch.int32, device=dev))

    wtab, wtags, wlocks = tab(8192)
    stab, stags, slocks = tab(64)
    eng.window_store(k, v, slots, pos.to(torch.int32), wtab, wtags, wlocks, stab, stags, slocks)
    ring = _ExactRing(2, n, KVH, D, torch.float16, dev)
    ring.write(k, v, pos.to(torch.int32), torch.ones(n, dtype=torch.int32, device=dev))  # request row 1

    qpos = torch.tensor([n - 1, n - 10, 500, 2, 63], dtype=torch.int32, device=dev)
    t = qpos.numel()
    query = torch.randn(t, H, D, device=dev, dtype=torch.float16)
    indices = torch.full((t, TOPK), -1, dtype=torch.int32, device=dev)
    for i, p in enumerate(qpos.tolist()):
        recent = torch.arange(max(0, p - 63), p + 1, device=dev)
        sinks = torch.arange(0, min(4, p + 1), device=dev)
        rest = torch.randperm(p + 1, device=dev)[:1500]
        sel = torch.unique(torch.cat((sinks, recent, rest)))[:TOPK]
        indices[i, : sel.numel()] = sel[torch.randperm(sel.numel(), device=dev)].to(torch.int32)
    q_to_req = torch.zeros(t, dtype=torch.int32, device=dev)
    q_rows = torch.ones(t, dtype=torch.int32, device=dev)
    scale, splits = D**-0.5, 4

    def stock(cache_, table_, idx, positions):
        return eng.decode_sparse(query, cache_, table_, q_to_req, idx, signs, cache_dtype, positions=positions,
                                 wtab=wtab if positions is not None else None,
                                 wtags=wtags if positions is not None else None,
                                 stab=stab if positions is not None else None,
                                 stags=stags if positions is not None else None, scale=scale, splits=splits)

    def ringk(cache_, table_, idx, positions, logical=None):
        out = torch.empty(t, H, D, dtype=torch.float32, device=dev)
        scratch = torch.empty(t, H, splits, D + 2, dtype=torch.float32, device=dev)
        torch.ops.exl3_octave.decode_sparse_ring(out, query, cache_, table_, q_to_req, idx, scratch, signs, scale,
                                                 splits, lay.kernel_code, positions, ring.data, ring.tags,
                                                 q_rows, logical)
        return out

    ref = stock(cache, table, indices, qpos)
    ref_noexact = stock(cache, table, indices, None)
    ok = True

    def report(name, a, b, tol):
        nonlocal ok
        err = (a - b).abs().max().item()
        good = err <= tol and torch.isfinite(a).all().item()
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: max |diff| {err:.3g} (tol {tol:g})")

    report("exact rows change the output (sanity)", ref, ref_noexact, float("inf"))
    print(f"     exact vs no-exact max |diff| {(ref - ref_noexact).abs().max().item():.3g}")
    report("1. resident: ring == stock", ringk(cache, table, indices, qpos), ref, 1e-3)

    # 2. hot buffer: copy every selected row to its own scrambled place
    flat_src = cache.permute(0, 2, 1, 3).reshape(pages * PAGE, KVH, lay.slot_bytes)
    rows = t * TOPK
    hot_pages = (rows + PAGE - 1) // PAGE
    hot = torch.zeros(hot_pages, PAGE, KVH, lay.slot_bytes, dtype=torch.uint8, device=dev)
    dst = torch.randperm(hot_pages * PAGE, device=dev)[:rows].view(t, TOPK).to(torch.int32)
    valid = indices >= 0
    src_slot = table[0, (indices.clamp(min=0) // PAGE).long()].long() * PAGE + indices.clamp(min=0) % PAGE
    hot.view(-1, KVH, lay.slot_bytes)[dst[valid].long()] = flat_src[src_slot[valid]]
    hot4 = hot.transpose(1, 2)  # [pages, heads, page, slot] view, as HiSparse's hot cache
    phys = torch.where(valid, dst, -1).contiguous()
    ident = torch.arange(hot_pages, dtype=torch.int32, device=dev).view(1, -1)
    report("2. hot rows + logical: ring == stock on written slots", ringk(hot4, ident, phys, qpos, indices), ref,
           1e-3)
    report("2b. hot rows, no exact: stock == stock on written slots", stock(hot4, ident, phys, None), ref_noexact,
           1e-3)
    report("3. no positions: ring == stock", ringk(cache, table, indices, None), ref_noexact, 1e-3)

    # 4. fused ring_store kernel == the torch reference write (two requests, padding, int64 indices, chunks)
    ra = _ExactRing(3, 256, KVH, D, torch.float16, dev)
    rb = _ExactRing(3, 256, KVH, D, torch.float16, dev)
    state_rows = torch.tensor([2, 0, 1], dtype=torch.int64, device=dev)  # batch request -> ring row
    for start in range(0, 600, 200):
        m = 150  # request 0: 150 tokens, request 1: 40 tokens, then 10 padding rows
        pos = torch.cat((torch.arange(start, start + m), torch.arange(start // 4, start // 4 + 40),
                         torch.zeros(10, dtype=torch.long))).to(dev)
        t2r = torch.cat((torch.zeros(m), torch.ones(40), torch.full((10,), 5))).to(dev, torch.int32)
        kk = torch.randn(pos.numel(), KVH, D, device=dev, dtype=torch.float16)
        vv = torch.randn(pos.numel(), KVH, D, device=dev, dtype=torch.float16)
        n_write = m + 40
        rows_ref = torch.where(t2r < 3, state_rows[t2r.clamp(max=2).long()], -1).to(torch.int32)
        ra.write(kk[:n_write], vv[:n_write], pos[:n_write].to(torch.int32), rows_ref[:n_write])
        q_rows_k = rb.store(kk, vv, pos, t2r, state_rows, pos.numel(), n_write)
        same_rows = torch.equal(q_rows_k, rows_ref)
        report(f"4. ring_store rows (chunk at {start})", q_rows_k.float(), rows_ref.float(), 0 if same_rows else -1)
    report("4. ring_store tags == torch write", rb.flat_tags[: rb.dump].float(), ra.flat_tags[: ra.dump].float(), 0)
    report("4. ring_store data == torch write", rb.flat[: rb.dump].float(), ra.flat[: ra.dump].float(), 0)
    print("PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
