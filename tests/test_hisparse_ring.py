"""CPU-only checks for the HiSparse Octave exact ring (vllm_plugin/exl3rocm/hisparse_qsa.py, octave_exact.py).

The ring stands in for vLLM's slot-tagged exact tables when HiSparse reads rows away from the slot they were
written to; these tests pin its write rules and the lookup rule the patched kernel applies."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
hq = pytest.importorskip("exl3rocm.hisparse_qsa")
oe = pytest.importorskip("exl3rocm.octave_exact")

KVH, D = 2, 8


def _lookup(ring, row, qpos, lp):
    """The patched kernel's ring_lookup: the exact K|V row for logical position lp, or None."""
    if row < 0 or row >= ring.rows or lp < 0 or qpos < lp:
        return None
    if qpos - lp < 64 and int(ring.tags[row, lp & (ring.recent - 1)]) == lp:
        return ring.data[row, lp & (ring.recent - 1)]
    if lp < 4 and int(ring.tags[row, ring.recent + lp]) == lp:
        return ring.data[row, ring.recent + lp]
    return None


def _kv(positions, row):
    """Distinct K and V per (row, position): K = pos + 1000 * row, V = -(that)."""
    base = (positions.float() + 1000 * row)[:, None, None].expand(-1, KVH, D)
    return base.clone(), -base.clone()


def _step(ring, positions, rows):
    positions = torch.as_tensor(positions)
    rows = torch.as_tensor(rows, dtype=torch.int32)
    k = torch.empty(len(positions), KVH, D)
    v = torch.empty_like(k)
    for r in rows.unique().tolist():
        m = rows == r
        k[m], v[m] = _kv(positions[m], max(r, 0))
    ring.write(k, v, positions.to(torch.int32), rows)


def _check_row(ring, row, qpos):
    for lp in range(max(0, qpos - 63), qpos + 1):
        got = _lookup(ring, row, qpos, lp)
        assert got is not None, (row, qpos, lp)
        assert float(got[0, 0]) == lp + 1000 * row and float(got[0, D]) == -(lp + 1000 * row)
    for lp in range(min(4, qpos + 1)):
        got = _lookup(ring, row, qpos, lp)
        assert got is not None and float(got[0, 0]) == lp + 1000 * row


def test_ring_size_holds_a_step_plus_window():
    assert hq._ExactRing(1, 1024, KVH, D, torch.float32, "cpu").recent == 2048
    assert hq._ExactRing(1, 8, KVH, D, torch.float32, "cpu").recent == 128
    assert hq._ExactRing(1, 1, KVH, D, torch.float32, "cpu").recent == 64


def test_chunked_prefill_then_decode_keeps_window_and_sinks():
    ring = hq._ExactRing(2, 256, KVH, D, torch.float32, "cpu")
    for start in range(0, 1024, 256):  # 4 chunks of 256 for row 1
        pos = list(range(start, start + 256))
        _step(ring, pos, [1] * 256)
        for q in (start, start + 100, start + 255):  # every query of the chunk, early ones included
            _check_row(ring, 1, q)
    for p in range(1024, 1100):  # decode
        _step(ring, [p], [1])
        _check_row(ring, 1, p)
    # far positions are never exact: the kernel's 64-position rule
    assert _lookup(ring, 1, 1099, 1000) is None
    # the other row is untouched
    assert _lookup(ring, 0, 10, 5) is None


def test_two_requests_in_one_step_and_padding():
    ring = hq._ExactRing(2, 64, KVH, D, torch.float32, "cpu")
    _step(ring, [0, 1, 2, 0, 1, 7, 9], [0, 0, 0, 1, 1, -1, 5])  # -1 and 5 are padding / out of range
    _check_row(ring, 0, 2)
    _check_row(ring, 1, 1)
    assert _lookup(ring, 0, 9, 7) is None and _lookup(ring, 0, 9, 9) is None
    assert int(ring.flat_tags[ring.dump]) == -1  # the write-off entry never gets a tag


def test_reused_row_never_matches_previous_request():
    ring = hq._ExactRing(1, 64, KVH, D, torch.float32, "cpu")
    for p in range(0, 300):
        _step(ring, [p], [0])
    # a new request in the same row starts over at position 0 and writes before it reads
    for p in range(0, 100):
        k, v = _kv(torch.tensor([p]), 3)  # different data
        ring.write(k, v, torch.tensor([p], dtype=torch.int32), torch.tensor([0], dtype=torch.int32))
        for lp in range(max(0, p - 63), p + 1):
            got = _lookup(ring, 0, p, lp)
            assert got is not None and float(got[0, 0]) == lp + 3000


def test_kernel_patch_applies_to_installed_vllm(tmp_path):
    up = oe.upstream_dir()
    if not (up / "geometry.hip").exists():
        pytest.skip("vLLM source tree not available")
    files = oe.prepare_sources(tmp_path)
    text = (tmp_path / "geometry_ring.hip").read_text()
    assert "octave_rdna4" not in text and "ring_lookup<T>" in text
    assert text.count("recent.tags") == 0  # both sparse kernels use the ring
    assert "launch_decode_sparse_ring" in (tmp_path / "kernels.h").read_text()
    assert [p.name for p in files] == ["binding.cpp", "geometry_ring.hip", "ring_store.hip"]


def test_chunked_resident_gather_matches_upstream(monkeypatch):
    from vllm.v1.hisparse.backend import HiSparseBackend

    torch.manual_seed(0)
    pool = torch.randint(0, 255, (12, 3, 16, 40), dtype=torch.uint8)  # [blocks, groups, block, row]: strided view
    source = pool[:, 1]
    rows = torch.randint(-1, 12 * 16, (150,), dtype=torch.int32)
    ref = torch.zeros(150, 40, dtype=torch.uint8)
    HiSparseBackend.gather_resident_rows(None, source, ref, rows)
    monkeypatch.setattr(hq, "_GATHER_CHUNK", 32)  # 5 chunks, the last one short
    got = torch.zeros(150, 40, dtype=torch.uint8)
    hq._gather_resident_rows_chunked(source, got, rows)
    assert torch.equal(got, ref)


def test_admit_after_prefix_hit_keeps_only_matching_sinks():
    ring = hq._ExactRing(2, 64, KVH, D, torch.float32, "cpu")
    toks = [11, 12, 13, 14, 15, 16]
    ring.admit(1, toks)
    for p in range(0, 200):
        _step(ring, [p], [1])
    # same first 4 tokens (a follow-up turn with a cached prefix of 150): sinks stay, recent entries go
    ring.admit(1, toks + [99])
    for lp in range(4):
        assert _lookup(ring, 1, 150, lp) is not None
    assert all(_lookup(ring, 1, 150, lp) is None for lp in range(150 - 63, 150))
    # the new request's own writes are exact again
    _step(ring, [150, 151], [1, 1])
    assert _lookup(ring, 1, 151, 150) is not None and _lookup(ring, 1, 151, 149) is None
    # different first tokens: nothing of the old request may be read
    ring.admit(1, [7, 12, 13, 14])
    assert all(_lookup(ring, 1, 151, lp) is None for lp in list(range(4)) + [150, 151])
    # a short prompt never keeps sinks (positions it has not written may belong to someone else)
    _step(ring, [0, 1, 2, 3], [1] * 4)
    ring.admit(1, [7, 12])
    assert _lookup(ring, 1, 3, 0) is None
    ring.admit(5, toks)  # out-of-range rows are ignored


def test_hisparse_elides_unused_octave_shadow_tables(monkeypatch):
    from types import SimpleNamespace as NS
    from exl3rocm import octave

    cfg_hs = NS(
        attention_config=NS(hisparse_config=object()),
        scheduler_config=NS(max_num_seqs=1),
        model_config=NS(dtype=torch.float16),
    )
    cfg_no = NS(attention_config=NS(hisparse_config=None))
    monkeypatch.delenv("EXL3_HISPARSE_DROP_WTAB", raising=False)
    monkeypatch.delenv("EXL3_HISPARSE_EXACT", raising=False)
    monkeypatch.delenv("EXL3_HISPARSE_QSA", raising=False)
    assert octave._hisparse_drop_wtab(cfg_hs) is True
    assert octave._hisparse_drop_wtab(cfg_no) is False
    monkeypatch.setenv("EXL3_HISPARSE_DROP_WTAB", "0")
    assert octave._hisparse_drop_wtab(cfg_hs) is False
    monkeypatch.delenv("EXL3_HISPARSE_DROP_WTAB", raising=False)
    monkeypatch.setenv("EXL3_HISPARSE_EXACT", "0")
    assert octave._hisparse_drop_wtab(cfg_hs) is False

    # restore_shadow_tables allocates full tables on CPU impl when elided
    impl = NS(
        octave_fmt=object(), num_kv_heads=2, head_size=8,
        _wtab=torch.zeros((0, 2, 16), dtype=torch.float16),
        _wtags=torch.full((0,), -1, dtype=torch.int32),
        _wlocks=torch.zeros((0,), dtype=torch.int32),
        _stab=torch.zeros((0, 2, 16), dtype=torch.float16),
        _stags=torch.full((0,), -1, dtype=torch.int32),
        _slocks=torch.zeros((0,), dtype=torch.int32),
    )
    octave.restore_shadow_tables(impl, cfg_hs)
    assert impl._wtab.shape == (2048, 2, 16)
    assert impl._stab.shape == (256, 2, 16)


def test_slim_ring_seed_prefill_and_chunked_write_match_full_ring():
    """A 128-entry persistent ring + shared 2048-entry prefill ring matches a full 2048-entry ring
    across multi-chunk prefill, two requests, prefix-hit admission, and subsequent decode."""
    full = hq._ExactRing(2, 1024, KVH, D, torch.float32, "cpu")
    slim = hq._ExactRing(2, 64, KVH, D, torch.float32, "cpu")
    shared = hq._ExactRing(2, 1024, KVH, D, torch.float32, "cpu")
    assert slim.recent == 128 and shared.recent == 2048

    def step_both(positions, rows):
        pos_t = torch.as_tensor(positions, dtype=torch.int32)
        row_t = torch.as_tensor(rows, dtype=torch.int32)
        k = torch.empty(len(positions), KVH, D)
        v = torch.empty_like(k)
        for r in row_t.unique().tolist():
            m = row_t == r
            k[m], v[m] = _kv(pos_t[m], max(r, 0))
        full.write(k, v, pos_t, row_t)
        if len(positions) > slim.recent - 63:
            slim.seed_prefill(shared)
            shared.write(k, v, pos_t, row_t)
            slim.write_chunked(k, v, pos_t, row_t)
            return shared
        slim.write(k, v, pos_t, row_t)
        return slim

    # 3 prefill chunks of 512 tokens for row 0, interleaved with chunks for row 1
    for start in (0, 512, 1024):
        pos = list(range(start, start + 512))
        active = step_both(pos, [0] * 512)
        for q in (start, start + 1, start + 63, start + 256, start + 511):
            for lp in list(range(min(4, q + 1))) + list(range(max(0, q - 63), q + 1)):
                g_full = _lookup(full, 0, q, lp)
                g_slim = _lookup(active, 0, q, lp)
                assert g_full is not None and g_slim is not None and torch.equal(g_full, g_slim)
        # Pollute shared prefill ring with another layer/row
        active1 = step_both(pos, [1] * 512)
        for q in (start, start + 511):
            _check_row(active1, 1, q)

    # Decode steps on row 0 and row 1 directly on slim ring
    for p in range(1536, 1610):
        active = step_both([p, p], [0, 1])
        assert active is slim
        for r in (0, 1):
            for lp in list(range(4)) + list(range(p - 63, p + 1)):
                g_full = _lookup(full, r, p, lp)
                g_slim = _lookup(slim, r, p, lp)
                assert g_full is not None and g_slim is not None and torch.equal(g_full, g_slim)
