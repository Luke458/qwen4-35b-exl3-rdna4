"""Host-RAM main KV for Qwen4 QSA on ROCm (RDNA4 Octave) through vLLM's HiSparse.

vLLM main's HiSparse keeps a sparse-attention model's full main K/V cache in pinned host memory: a GPU
"resident" pool caches recent pages (write-back), a per-request GPU "hot" buffer holds the rows the
indexer selected, and each decode step copies in only the selected rows that are missing. Prefill stages
each layer's prefix rows into a temporary GPU buffer. vLLM wires it for the NVIDIA Qwen4 QSA backend
(``models/qwen4_exp/nvidia/qsa_hisparse.py``); its ROCm runtime and kernels (``ROCmHiSparseBackend``,
``csrc/hisparse_kernels.cu``) are built for gfx1201 too, but the AMD QSA owner (``amd/qsa.py``), the one
with the Octave cache, never calls them. This module adds that wiring, following the NVIDIA path:

- the main K/V spec gets ``cache_role=SPARSE`` (+ top-k width, index-group leader), so HiSparse lays out
  a host source group plus GPU resident and hot groups; the indexer caches already carry the INDEXER role;
- each QSA layer builds its HiSparse index group and uses a backend whose metadata builder adds the batch
  fields HiSparse reads (decodes first, token-to-request, prefill staging plan);
- ``_run_qsa`` writes K/V into the resident view, mirrors it to the host (``finish_kv_update``) and runs
  Octave sparse attention over: the resident view (every context page on the GPU), the hot buffer (decode
  rows resolved by HiSparse's residency kernel) or the staged prefix (prefill rows).

Octave's exact window (fp16 copies of the last 64 and first 4 selected positions) is tagged by the cache
slot a token was written to. Hot and staged rows live at other slots, so these paths read exact rows from a
per-request ring keyed by logical position instead (``_ExactRing``, kernel ``octave_exact.py``; bit-identical
to the stock kernel on written slots, vllm_plugin/tools/check_octave_exact.py). With prefix caching, a request
that starts after a cached prefix never writes those positions: on admission its row's recent entries are
cleared and its sinks kept only if the row's previous request had the same first 4 tokens
(``_ExactRing.admit``), so the 63 positions before the hit are read packed until new tokens replace them.
Without that kernel (or with EXL3_HISPARSE_EXACT=0) those paths run without exact rows, ~40% more KL vs FP16.

Two allocator fixes keep the 16 GB desktop card under its limit at long context: one shared prefill
staging buffer (``_install_persistent_staging``) and a bounded cache trim on prefill steps
(``_maybe_trim_cache``).

GPU pool sizing (``--kv-cache-memory-bytes``): HiSparse's own "GPU + host KV cache size" figure is about 1.3x
optimistic for one long request. Each 2,112-token page costs one indexer block for good, plus 5 resident
blocks (one per QSA group) until its host copy completes, and about two pages are in flight; the request's
linear-attention state takes ~33 blocks. A request of C tokens needs about 33 + C / 2112 + 31 blocks of
~2.07 MiB (octave_k3v4); short of that the scheduler preempts and re-prefills the request from the start,
forever (a 256k context needs ~190 blocks: 440 MiB).

Enabled by ``--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both",
"kv_connector_extra_config":{"host_pool_gib":N}}'``; without it nothing here changes behaviour.
Octave caches on RDNA4 only. Not wired for the MTP drafter's QSA layer.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger("vllm.exl3rocm")


def _hisparse_on(vllm_config) -> bool:
    return getattr(vllm_config.attention_config, "hisparse_config", None) is not None


def _row_width(layer) -> int:
    """Elements of the KV cache dtype per token row: every KV head's K and V (or packed Octave slot)."""
    impl = layer.impl
    if impl.octave_fmt is not None:
        return layer.num_kv_heads * impl.octave_fmt.slot_bytes
    return layer.num_kv_heads * 2 * layer.head_dim


def _make_backend(amd, hs):
    class Exl3AmdQSAHiSparseMetadataBuilder(hs.Qwen4ExpQSAHiSparseMetadataBuilder, amd.Qwen4ExpROCmQSAMetadataBuilder):
        """HiSparse batch fields (nvidia/qsa_hisparse.py) on top of the ROCm builder's Octave workspace."""

    class Exl3AmdQSAHiSparseBackend(amd.Qwen4ExpQSABackend):
        @staticmethod
        def get_builder_cls():
            return Exl3AmdQSAHiSparseMetadataBuilder

        @classmethod
        def supports_kv_connector(cls) -> bool:
            return True

    return Exl3AmdQSAHiSparseBackend


def _kv_view(layer, rows: torch.Tensor) -> torch.Tensor:
    """[blocks, block_size, row] token rows as the Octave cache layout [blocks, KV heads, block_size, slot]."""
    slot = rows.shape[-1] // layer.num_kv_heads
    return rows.unflatten(-1, (layer.num_kv_heads, slot)).transpose(1, 2)


class _Identity:
    """Graph-stable identity block table and zero request map for attention over hot-buffer rows."""

    def __init__(self):
        self.table = None
        self.zeros = None

    def get(self, pages: int, rows: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.table is None or self.table.shape[1] < pages or self.table.device != device:
            self.table = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)
        if self.zeros is None or self.zeros.shape[0] < rows or self.zeros.device != device:
            self.zeros = torch.zeros(max(rows, 64), dtype=torch.int32, device=device)
        return self.table[:, :pages], self.zeros[:rows]


_IDENTITY = _Identity()


class _ExactRing:
    """Per-layer exact K/V rows keyed by request state row and logical position (csrc/octave_exact/exact_ring.h).

    Written after every K/V update with graph-safe scatters; read by exl3_octave.decode_sparse_ring on the
    resident, hot and staged paths alike. `recent` holds a whole step (a power of two >= the step's tokens
    + 63), so each position within 63 of a query still holds this request's own row when it is read. One
    extra entry past the last row takes padded tokens' writes and is never read."""

    SINKS = 4

    def __init__(self, rows: int, step_tokens: int, kv_heads: int, head_dim: int, dtype, device):
        self.rows = rows
        self.recent = 1 << max(6, (step_tokens + 63 - 1).bit_length())  # >= step + 63
        self.entries = self.recent + self.SINKS
        self.dump = rows * self.entries
        self.flat = torch.zeros(self.dump + 1, kv_heads, 2 * head_dim, dtype=dtype, device=device)
        self.flat_tags = torch.full((self.dump + 1,), -1, dtype=torch.int32, device=device)
        self.data = self.flat[: self.dump].view(rows, self.entries, kv_heads, 2 * head_dim)
        self.tags = self.flat_tags[: self.dump].view(rows, self.entries)
        self.sink_tokens: list[tuple[int, ...] | None] = [None] * rows  # tokens the row's sink entries belong to

    def admit(self, row: int, token_ids) -> None:
        """A new request takes `row`. With prefix caching it may start past positions it never writes, so
        the previous occupant's entries must not be read as its own: the recent entries are cleared, and the
        sink entries kept only when both requests start with the same 4 tokens (K/V at positions 0-3 depend
        on nothing else). Stream-ordered GPU fills, no sync."""
        if not 0 <= row < self.rows:
            return
        first = tuple(int(t) for t in token_ids[: self.SINKS])
        if len(first) == self.SINKS and first == self.sink_tokens[row]:
            self.tags[row, : self.recent].fill_(-1)
        else:
            self.tags[row].fill_(-1)
            self.sink_tokens[row] = first if len(first) == self.SINKS else None

    def store(self, key, value, positions, token_to_req, state_rows, num_query: int, num_write: int):
        """GPU: one kernel resolves each query's ring row (state_rows[token_to_req]) and writes the first
        num_write tokens' K|V; returns the int32 rows. Same result as `write` (the CPU/reference version)."""
        q_rows = torch.empty(num_query, dtype=torch.int32, device=key.device)
        torch.ops.exl3_octave.ring_store(key, value, positions, token_to_req[:num_query], state_rows, q_rows,
                                         num_write, self.data, self.tags)
        return q_rows

    def nbytes(self) -> int:
        return self.flat.numel() * self.flat.element_size() + self.flat_tags.numel() * 4

    def seed_prefill(self, dst: "_ExactRing") -> None:
        """Copy this compact persistent ring's live recent + sink entries into a wider shared prefill ring `dst`.

        Stream-ordered GPU ops, zero host sync. Every valid recent entry lands at `tag & (dst.recent - 1)` so
        a chunk of up to `dst.recent - 63` tokens can write into `dst` without colliding with prior-chunk tail
        positions `[P - 63, P - 1]`."""
        dst.flat_tags.fill_(-1)
        dst.data[:, dst.recent:].copy_(self.data[:, self.recent:])
        dst.tags[:, dst.recent:].copy_(self.tags[:, self.recent:])
        src_tags = self.tags[:, :self.recent]
        ok = src_tags >= 0
        dst_slot = torch.where(ok, src_tags.long() & (dst.recent - 1), 0)
        row_off = torch.arange(self.rows, device=src_tags.device, dtype=torch.long)[:, None] * dst.entries
        flat_dst = torch.where(ok, row_off + dst_slot, dst.dump).reshape(-1)
        dst.flat.index_copy_(0, flat_dst, self.data[:, :self.recent].reshape(-1, *self.data.shape[2:]))
        dst.flat_tags.index_copy_(0, flat_dst, torch.where(ok, src_tags, -1).reshape(-1))

    def store_chunked(self, key, value, positions, token_to_req, state_rows, num_write: int) -> None:
        """Write `num_write` tokens into this ring in chronological slices of at most `self.recent` tokens so
        no two parallel blocks within a launch collide on `pos & (self.recent - 1)`. Leaves the exact last
        `self.recent` positions and all sinks `< 4` of every request in the chunk."""
        step = self.recent
        for start in range(0, num_write, step):
            end = min(num_write, start + step)
            n = end - start
            self.store(
                key[start:end],
                value[start:end],
                positions[start:end],
                token_to_req[start:end],
                state_rows,
                n,
                n,
            )

    def write_chunked(self, key: torch.Tensor, value: torch.Tensor, positions: torch.Tensor, rows: torch.Tensor) -> None:
        """CPU/reference equivalent of `store_chunked`."""
        n = key.shape[0]
        step = self.recent
        for start in range(0, n, step):
            end = min(n, start + step)
            self.write(key[start:end], value[start:end], positions[start:end], rows[start:end])

    def write(self, key: torch.Tensor, value: torch.Tensor, positions: torch.Tensor, rows: torch.Tensor) -> None:
        n = key.shape[0]
        if n == 0:
            return
        pos = positions[:n].long()
        row = rows[:n].long()
        ok = (row >= 0) & (row < self.rows) & (pos >= 0)
        kv = torch.cat((key[:n], value[:n]), dim=-1).to(self.flat.dtype)
        tag = torch.where(ok, pos, -1).to(torch.int32)
        recent = torch.where(ok, row * self.entries + (pos & (self.recent - 1)), self.dump)
        self.flat.index_copy_(0, recent, kv)
        self.flat_tags.index_copy_(0, recent, tag)
        sink = ok & (pos < self.SINKS)
        sink_idx = torch.where(sink, row * self.entries + self.recent + pos.clamp(0, self.SINKS - 1), self.dump)
        self.flat.index_copy_(0, sink_idx, kv)
        self.flat_tags.index_copy_(0, sink_idx, torch.where(sink, tag, -1))


def _attend(layer, query, cache4d, block_table, q_to_req, indices, positions, out, *, q_rows=None,
            logical=None, ring_override=None) -> None:
    """Octave sparse attention of `query` rows over `indices` (logical positions through `block_table`).

    With the layer's exact ring and `q_rows`, exact recent/sink rows come from the ring (by logical position:
    `logical`, or the indices themselves); otherwise, with `positions`, from vLLM's slot-tagged tables, which
    is only valid when the rows are read from the slots they were written to."""
    impl = layer.impl
    n = query.shape[0]
    if n == 0:
        return
    signs = impl._octave_sign_bits(query.device)
    mid_o, splits, fp32_out = impl._octave_buffers(n, query.device)
    ring = ring_override if ring_override is not None else getattr(layer, "_exl3_ring", None)
    if ring is not None and q_rows is not None and positions is not None:
        hip = impl._octave_rdna4
        fp32_out, mid_o = hip._buffers(query, splits, fp32_out, mid_o, 1024)
        torch.ops.exl3_octave.decode_sparse_ring(
            fp32_out, query, cache4d, block_table, q_to_req, indices, mid_o, signs, impl.scale, splits,
            hip.layout(impl.kv_cache_dtype).kernel_code, positions, ring.data, ring.tags, q_rows[:n],
            None if logical is None else logical[:n])
        out.copy_(fp32_out)
        return
    exact = positions is not None
    impl._octave_rdna4.decode_sparse(
        query,
        cache4d,
        block_table,
        q_to_req,
        indices,
        signs,
        impl.kv_cache_dtype,
        positions=positions,
        wtab=impl._wtab if exact else None,
        wtags=impl._wtags if exact else None,
        stab=impl._stab if exact else None,
        stags=impl._stags if exact else None,
        scale=impl.scale,
        splits=splits,
        out=fp32_out,
        scratch=mid_o,
    )
    out.copy_(fp32_out)


def _hot_indices(physical: torch.Tensor, hot) -> torch.Tensor:
    """HiSparse attention rows (block * attention_block_stride + offset, -1 = masked) as positions in
    `hot.attention_cache` through an identity block table. PagedCacheView.bind makes attention_cache
    either a flat [rows / block_size, block_size, row] view of the slab, where the attention row already is
    the flat row, or (blocks not whole pages apart) the strided per-block view, where block and offset have
    to be re-packed with the view's block size."""
    row_stride, block_size = hot.attention_block_stride, hot.block_size
    if row_stride == block_size or hot.attention_cache is not hot.cache:
        return physical
    page = torch.div(physical, row_stride, rounding_mode="floor")
    pos = page * block_size + (physical - page * row_stride)
    return torch.where(physical >= 0, pos, physical).to(torch.int32)


_DEBUG = {"left": int(os.environ.get("EXL3_HISPARSE_DEBUG", "0") or 0)}


def _dbg(msg: str, *args) -> None:
    """EXL3_HISPARSE_DEBUG=N: synchronize and log the first N steps' paths (eager runs only)."""
    torch.cuda.synchronize()
    logger.info("exl3rocm HiSparse debug [alloc %.0f MiB, reserved %.0f MiB]: " + msg,
                torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20, *args)


_TRIM = {"mib": int(os.environ.get("EXL3_HISPARSE_TRIM_MIB", "512") or 0), "layer": None, "count": 0}
# EXL3_HISPARSE_MEMLOG=N: log torch's allocated/reserved and the card's used VRAM every N prefill steps
_MEMLOG = {"every": int(os.environ.get("EXL3_HISPARSE_MEMLOG", "0") or 0), "step": 0}


def _maybe_trim_cache(layer) -> None:
    """Release the caching allocator's free blocks once per prefill step when they exceed the threshold.

    HiSparse's per-step staging plan tensors grow with the prefix; each time one outgrows every cached
    free block the allocator maps a new segment and keeps the old ones, so `reserved` creeps up by ~10 MiB
    per 1k-token chunk at 100k+ tokens while `allocated` stays flat. Eager prefill steps only (never inside
    a graph capture), checked at the first QSA layer of the step; EXL3_HISPARSE_TRIM_MIB=0 disables.
    """
    if _TRIM["layer"] is None:
        _TRIM["layer"] = layer.layer_name
    if layer.layer_name != _TRIM["layer"] or torch.cuda.is_current_stream_capturing():
        return
    snap = os.environ.get("EXL3_HISPARSE_MEMSNAP")  # debug: allocator history from prefill step 1, dump at 60
    if snap:
        _MEMLOG["snap_step"] = _MEMLOG.get("snap_step", 0) + 1
        if _MEMLOG["snap_step"] == 1:
            torch.cuda.memory._record_memory_history(max_entries=200000)
        elif _MEMLOG["snap_step"] == 60:
            torch.cuda.memory._dump_snapshot(snap)
            torch.cuda.memory._record_memory_history(enabled=None)
            logger.info("exl3rocm: HiSparse allocator snapshot written to %s", snap)
    if _MEMLOG["every"] > 0:
        _MEMLOG["step"] += 1
        if (_MEMLOG["step"] - 1) % _MEMLOG["every"] == 0:
            free, total = torch.cuda.mem_get_info()
            alloc, res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            logger.info("exl3rocm HiSparse mem step %d: allocated %.0f reserved %.0f max_allocated %.0f "
                        "card used %.0f MiB", _MEMLOG["step"], alloc / 2**20, res / 2**20,
                        torch.cuda.max_memory_allocated() / 2**20, (total - free) / 2**20)
    if _TRIM["mib"] <= 0:
        return
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > _TRIM["mib"] << 20:
        torch.cuda.empty_cache()
        _TRIM["count"] += 1
        if _TRIM["count"] in (1, 10, 100, 1000):
            logger.info("exl3rocm: HiSparse prefill released the allocator cache (%d times)", _TRIM["count"])


def run_qsa_hisparse(layer, hidden_states, positions, query, key, value, output, qkv=None, gate=None) -> None:
    """HiSparse variant of the AMD `Qwen4ExpQSAAttention._run_qsa` (Octave, non-fused prepare)."""
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    if not isinstance(metadata, dict):
        output.zero_()
        if gate is not None:
            gate.zero_()
        return
    main = metadata[layer.layer_name]
    num_tokens = main.num_actual_tokens
    indexer_metadata = metadata[layer.indexer.raw_key_cache.prefix]
    group = layer.index_group
    group.prepare_for_batch(0, main)
    cache = group.cache(0)
    resident_rows, slot_mapping, num_rows = cache.write_target(num_tokens, main.slot_mapping.shape[0])
    selected, main_outputs = layer.indexer(
        hidden_states,
        positions,
        layer.topk_indices_buffer[:num_tokens],
        attn=layer,
        qkv=qkv,
        slot_mapping=slot_mapping,
        gate_out=gate,
    )
    if main_outputs is not None:
        raise RuntimeError("exl3rocm HiSparse QSA: the fused QSA prepare is not supported")
    impl = layer.impl
    ring = getattr(layer, "_exl3_ring", None)
    if ring is not None and impl._octave_rdna4 is not None and impl.octave_fmt is not None:
        # Exact rows come exclusively from `_ExactRing`; skip writing unused slot-tagged `_wtab/_stab`.
        n_upd = slot_mapping.shape[0]
        if n_upd > 0:
            impl._octave_positions = indexer_metadata.logical_positions[:n_upd].to(torch.int32)
            signs = impl._octave_sign_bits(key.device)
            impl._octave_rdna4.store(
                key[:n_upd],
                value[:n_upd],
                _kv_view(layer, resident_rows),
                slot_mapping,
                signs,
                impl.kv_cache_dtype,
            )
    else:
        impl.do_kv_cache_update(
            layer,
            key,
            value,
            _kv_view(layer, resident_rows),
            slot_mapping,
            positions=indexer_metadata.logical_positions,
        )
    cache.finish_kv_update()
    q_rows = None
    active_ring = ring
    prefill_ring = None
    if ring is not None and num_tokens:
        # Slim ring (recent=128) covers decode & small batches directly (graph-safe); larger eager prefill
        # chunks temporarily expand into a single shared 2048-row prefill ring across all QSA layers (-37 MiB).
        if num_write_exceeds_ring := (num_rows > ring.recent - 63):
            prefill_ring = _get_prefill_ring(ring, max(num_rows, getattr(layer, "_exl3_ring_prefill_tokens", num_rows)))
            ring.seed_prefill(prefill_ring)
            active_ring = prefill_ring
        q_rows = active_ring.store(key, value, indexer_metadata.logical_positions, indexer_metadata.token_to_req,
                                   cache.runtime.request_state_indices, num_tokens, num_rows)
        if num_write_exceeds_ring and num_rows > 0:
            ring.store_chunked(key, value, indexer_metadata.logical_positions, indexer_metadata.token_to_req,
                               cache.runtime.request_state_indices, num_rows)

    debug = (_DEBUG["left"] > 0 and not torch.cuda.is_current_stream_capturing()
             and (os.environ.get("EXL3_HISPARSE_DEBUG_LAYER") is None
                  or layer.layer_name.endswith(f"layers.{os.environ['EXL3_HISPARSE_DEBUG_LAYER']}.self_attn.attn"))
             and (os.environ.get("EXL3_HISPARSE_DEBUG_ALL") == "1" or (
                 not cache.all_context_pages_resident
                 and (main.num_decode_tokens > 0) == (os.environ.get("EXL3_HISPARSE_DEBUG_DECODE", "0") == "1"))))
    if debug:
        _DEBUG["left"] -= 1
        lp = indexer_metadata.logical_positions[:num_tokens]
        _dbg("%s tokens=%d decode=%d resident=%s positions %d..%d kv written", layer.layer_name, num_tokens,
             main.num_decode_tokens, cache.all_context_pages_resident, int(lp[0]) if num_tokens else -1,
             int(lp[num_tokens - 1]) if num_tokens else -1)
    output.zero_()
    if num_tokens == 0:
        return
    q_positions = impl._octave_positions[:num_tokens]
    token_to_req = indexer_metadata.token_to_req[:num_tokens]
    out = output[:num_tokens]
    query = query[:num_tokens]
    selected = selected[:num_tokens]

    if cache.all_context_pages_resident and main.num_decode_tokens < num_tokens:
        # Every selected page is GPU-resident at the slot it was written to: exact tables apply. Only for
        # batches with prefill tokens, as upstream: pure decode runs inside FULL cudagraphs, so it always takes
        # the graph-safe physical (hot) path; a Python branch on per-step residency would be frozen at capture.
        state_rows = cache.runtime.request_state_indices[token_to_req.long()]
        _attend(layer, query, _kv_view(layer, cache.view.cache), cache.block_table, state_rows, selected,
                q_positions, out, q_rows=q_rows, ring_override=active_ring)
        if debug:
            _dbg("resident attention done")
        return

    num_decode = main.num_decode_tokens
    if num_decode:
        logical = selected[:num_decode]
        group.set_logical_topk_ready(0)
        physical = group.convert_logical_to_physical_topk(
            0, logical, main, block_stride_rows=None, return_valid_counts=False
        )
        if debug:
            _dbg("decode rows resolved: attention stride %d, block %d, flat view %s, %d valid of %d",
                 cache.runtime.hot.attention_block_stride, cache.runtime.hot.block_size,
                 cache.runtime.hot.attention_cache is not cache.runtime.hot.cache,
                 int((physical >= 0).sum()), physical.numel())
        hot = cache.runtime.hot
        cache4d = _kv_view(layer, hot.attention_cache)
        table, zeros = _IDENTITY.get(cache4d.shape[0], num_decode, query.device)
        # hot rows are not the written slots: exact rows only through the ring (by logical position)
        _attend(layer, query[:num_decode], cache4d, table, zeros, _hot_indices(physical, hot),
                q_positions[:num_decode] if active_ring is not None else None, out[:num_decode],
                q_rows=None if q_rows is None else q_rows[:num_decode], logical=logical,
                ring_override=active_ring)
        if debug:
            _dbg("decode attention done")
    if num_decode < num_tokens:
        _maybe_trim_cache(layer)
        host_rows = cache.runtime.host_cache.view(-1, main.block_size, cache.runtime.row_width)
        staged, table, req_ids = group.stage_prefill_rows(0, host_rows, main)
        if debug:
            _dbg("staged %s rows, table %s", tuple(staged.shape), tuple(table.shape))
        _attend(layer, query[num_decode:], _kv_view(layer, staged), table, req_ids, selected[num_decode:],
                q_positions[num_decode:] if active_ring is not None else None, out[num_decode:],
                q_rows=None if q_rows is None else q_rows[num_decode:], ring_override=active_ring)
        if debug:
            _dbg("prefill attention done")


_PREFILL_RINGS: dict[tuple, "_ExactRing"] = {}


def _get_prefill_ring(ring: "_ExactRing", step_tokens: int) -> "_ExactRing":
    """One shared wide exact ring across all QSA layers for eager prefill chunks (> 65 tokens)."""
    need = 1 << max(6, (step_tokens + 63 - 1).bit_length())
    key = (ring.flat.device, ring.rows, ring.data.shape[2], ring.data.shape[3] // 2, ring.flat.dtype)
    pr = _PREFILL_RINGS.get(key)
    if pr is None or pr.recent < need:
        pr = _PREFILL_RINGS[key] = _ExactRing(
            ring.rows, step_tokens, ring.data.shape[2], ring.data.shape[3] // 2, ring.flat.dtype, ring.flat.device
        )
        logger.info_once("exl3rocm: HiSparse shared prefill exact ring %d recent + %d sink rows x %d requests "
                         "(%.1f MiB shared across all QSA layers)", pr.recent, pr.SINKS, pr.rows, pr.nbytes() / 2**20)
    return pr


def _make_ring(layer, vllm_config) -> "_ExactRing | None":
    """The layer's exact ring, or None (exact rows then off on the hot and staged paths)."""
    if os.environ.get("EXL3_HISPARSE_EXACT", "1") == "0":
        return None
    try:
        from . import octave_exact

        if not octave_exact.load():
            raise RuntimeError("op not registered")
    except Exception as e:
        logger.warning_once("exl3rocm: Octave exact-ring kernel unavailable (%s); HiSparse runs without Octave "
                            "exact rows (about 40%% more KL vs FP16)", e)
        return None
    sched = vllm_config.scheduler_config
    max_batched = int(sched.max_num_batched_tokens)
    slim = os.environ.get("EXL3_HISPARSE_SLIM_RING", "1") != "0" and max_batched > 64
    step_tokens = 64 if slim else max_batched
    ring = _ExactRing(int(sched.max_num_seqs), step_tokens, layer.num_kv_heads,
                      layer.head_dim, vllm_config.model_config.dtype, layer.topk_indices_buffer.device)
    layer._exl3_ring_prefill_tokens = max_batched
    if slim:
        _get_prefill_ring(ring, max_batched)
    logger.info_once("exl3rocm: HiSparse Octave exact ring %d recent + %d sink rows x %d requests "
                     "(%.2f MiB per layer%s)", ring.recent, ring.SINKS, ring.rows, ring.nbytes() / 2**20,
                     "; shared prefill ring" if slim else "")
    _RINGS.append(ring)
    _install_ring_admission()
    return ring


_RINGS: list[_ExactRing] = []


def _install_ring_admission() -> None:
    """Tell every exact ring when the model runner gives a request state row (= HiSparse's state row,
    `input_batch.idx_mapping`) to a new or resumed request."""
    from vllm.v1.worker.gpu import states

    cls = states.RequestState
    if getattr(cls.add_request, "_exl3_ring", False):
        return
    orig = cls.add_request

    def add_request(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens, *args, **kw):
        orig(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens, *args, **kw)
        row = self.req_id_to_index[req_id]
        for ring in _RINGS:
            ring.admit(row, all_token_ids)

    add_request._exl3_ring = True
    cls.add_request = add_request


_STAGING = {"max_rows": 0, "buf": None}


_GATHER_CHUNK = 32768


def _gather_resident_rows_chunked(source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor) -> None:
    """`HiSparseBackend.gather_resident_rows` in fixed-size pieces.

    Upstream gathers the whole prefix at once (`source[rows // block, rows % block]`): a temporary as large as
    the staged prefix (~42 MiB at 85k tokens per layer), a little larger every prefill step, so the caching
    allocator kept mapping new segments (+40-60 MiB reserved every ~4 steps with MTP at 128k). Chunks of at
    most _GATHER_CHUNK rows keep every temporary at a size the allocator can reuse. Same rows, same result.
    """
    block_size = source.shape[1]
    n = row_ids.shape[0]
    for start in range(0, n, _GATHER_CHUNK):
        end = min(n, start + _GATHER_CHUNK)
        rows = row_ids[start:end].to(torch.long).clamp_min_(0)
        payload = source[rows // block_size, rows % block_size]
        dst = destination[start:end]
        if payload.dtype != dst.dtype:
            payload = payload.contiguous().view(dst.dtype)
        dst.copy_(payload)


def _install_persistent_staging() -> None:
    """Stage each prefill layer's host prefix into one persistent buffer.

    Upstream `HiSparseRuntime.gather_prefill_cache` allocates a fresh [prefix blocks, block, row] tensor per
    layer and chunk. The prefix grows every chunk, so no freed block fits the next request and the caching
    allocator's reserve grows by about one staging buffer per chunk (~35 MiB per chunk past 50k tokens with
    Octave rows); on a 16 GB desktop card that crosses the VRAM limit long before a real OOM would make the
    allocator release its cache. One buffer sized for max_model_len (~130 MiB at 256k), shared by every
    layer's runtime (each QSA layer has its own), is reused instead: layers stage and attend in order on one
    stream, so a layer's staging is consumed before the next layer overwrites it.
    """
    from vllm.utils.math_utils import cdiv
    from vllm.v1.hisparse import runtime as rt

    cls = rt.HiSparseRuntime
    if getattr(cls.gather_prefill_cache, "_exl3", False):
        return
    orig = cls.gather_prefill_cache

    def gather_prefill_cache(self, kv_cache, plan, resident_cache=None):
        max_rows = _STAGING["max_rows"]
        if max_rows <= 0 or kv_cache.shape[1] != plan.block_size:
            return orig(self, kv_cache, plan, resident_cache=resident_cache)
        row_width = kv_cache.shape[-1]
        num_blocks = plan.row_ids.shape[1] // plan.block_size
        need = max(num_blocks, cdiv(rt._MIN_STAGED_PREFILL_KV_ROWS, plan.block_size))
        buf = _STAGING["buf"]  # one buffer for every layer's runtime
        if (buf is None or buf.shape[0] < need or buf.shape[1:] != (plan.block_size, row_width)
                or buf.dtype != kv_cache.dtype or buf.device != plan.block_table.device):
            _STAGING["buf"] = None
            blocks = max(need, cdiv(max_rows, plan.block_size) + 1)
            buf = _STAGING["buf"] = torch.empty((blocks, plan.block_size, row_width), dtype=kv_cache.dtype,
                                                   device=plan.block_table.device)
            logger.info_once("exl3rocm: HiSparse prefill staging buffer %.0f MiB (%d blocks)",
                             buf.numel() * buf.element_size() / 2**20, blocks)
        staged = buf[:num_blocks]
        if plan.gpu_row_ids is not None and resident_cache is not None:
            _gather_resident_rows_chunked(resident_cache, staged.view(-1, row_width), plan.gpu_row_ids[0])
        self.cache_ops.hisparse_gather_plan(kv_cache.view(-1, row_width), staged, plan.row_ids, plan.dst_rows,
                                            plan.miss_mask)
        return staged

    gather_prefill_cache._exl3 = True
    cls.gather_prefill_cache = gather_prefill_cache


def _install_sched_debug() -> None:
    """EXL3_HISPARSE_DEBUG_SCHED=N: log the scheduler-side GPU pool state every N residency updates."""
    every = int(os.environ.get("EXL3_HISPARSE_DEBUG_SCHED", "0") or 0)
    if every <= 0:
        return
    from vllm.v1.hisparse import coordinator as co

    cls = co.HiSparseCoordinator
    orig = cls.update_residency
    count = {"n": 0}

    def update_residency(self, request_id):
        orig(self, request_id)
        count["n"] += 1
        if count["n"] % every:
            return
        st = self.request_states.get(request_id)
        logger.info(
            "exl3rocm HiSparse sched: free %d/%d blocks (watermark %d), resident pages %d, host-readable %s, "
            "hot required %s, valid %d, pending %d, pinned_clean %d, unpinned %d, managers %s",
            self.gpu_pool.get_num_free_blocks(), self.gpu_pool.num_gpu_blocks, self.transition_watermark,
            self._num_resident_pages(request_id), self._can_read_from_host(request_id),
            [request_id in m.hot_required for m in self.hot_managers],
            len(st.valid_pages) if st else -1, len(st.pending_pages) if st else -1,
            len(st.pinned_clean) if st else -1, len(st.unpinned_pages) if st else -1,
            {type(m).__name__: len(m.req_to_blocks.get(request_id, ())) for m in
             (*self.resident_managers, *self.hot_managers)})

    cls.update_residency = update_residency


_TOPK_SHARED: dict = {}


def _share_topk_buffer(layer, config, kwargs):
    """The target model's QSA layers share one top-k index buffer (max_num_batched_tokens x indexer width, 8 MiB
    each at 1,024 tokens): each layer writes it and reads it back inside its own forward. The MTP layer keeps its
    own, because the drafter carries its step-0 rows across draft steps (compact_topk_indices)."""
    buf = getattr(layer, "topk_indices_buffer", None)
    lid = kwargs.get("layer_id")
    if (os.environ.get("EXL3_QSA_SHARED_TOPK", "1") == "0" or not isinstance(buf, torch.Tensor) or lid is None
            or lid >= int(getattr(config, "num_hidden_layers", 0)) or "mtp" in str(kwargs.get("prefix", ""))):
        return
    key = (buf.device, tuple(buf.shape), buf.dtype)
    shared = _TOPK_SHARED.setdefault(key, buf)
    if shared is not buf:
        layer.topk_indices_buffer = shared


def install() -> None:
    if os.environ.get("EXL3_HISPARSE_QSA", "1") == "0":
        return
    try:
        from . import hisparse_resolver

        hisparse_resolver.install()
    except Exception as e:
        logger.warning("exl3rocm: HiSparse L2 resolver not installed: %s", e)
    try:
        _install_sched_debug()
    except Exception as e:  # debug only
        logger.warning("exl3rocm: HiSparse scheduler debug not installed: %s", e)
    try:
        from vllm.models.qwen4_exp.amd import model  # noqa: F401  (qsa <-> qsa_indexer import cycle)
        from vllm.models.qwen4_exp.amd import qsa as amd
        from vllm.models.qwen4_exp.nvidia import qsa_hisparse as hs
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.v1.kv_cache_interface import SparseCacheRole
    except Exception as e:  # not a ROCm build, or a vLLM without Qwen4 / HiSparse
        logger.debug("exl3rocm: HiSparse QSA wiring not installed: %s", e)
        return
    cls = amd.Qwen4ExpQSAAttention
    if getattr(cls.__init__, "_exl3_hisparse", False):
        return
    backend = _make_backend(amd, hs)
    orig_init, orig_spec, orig_run = cls.__init__, cls.get_kv_cache_config, cls._run_qsa

    @functools.wraps(orig_init)
    def __init__(self, *args, vllm_config, config, **kwargs):
        orig_init(self, *args, vllm_config=vllm_config, config=config, **kwargs)
        _share_topk_buffer(self, config, kwargs)
        self.index_group = None
        self.hisparse_cache = None
        if not _hisparse_on(vllm_config):
            return
        if self.impl.octave_fmt is None or self.impl._octave_rdna4 is None:
            raise NotImplementedError("exl3rocm HiSparse QSA supports Octave KV caches on RDNA4 only")
        if self.use_fused_qsa_prepare:
            raise NotImplementedError("exl3rocm HiSparse QSA does not support the fused QSA prepare")
        compress = int(config.indexer_compress_ratio)
        group = hs.build_qsa_hisparse_index_group(
            vllm_config,
            int(config.indexer_budget) // compress,
            compress,
            row_width=_row_width(self),
            kv_cache_dtype=self.kv_cache_dtype,
            device=self.topk_indices_buffer.device,
        )
        if group.logical_topk_indices.shape[1] != self.indexer.output_width:
            raise RuntimeError(
                f"exl3rocm HiSparse QSA: selection width {group.logical_topk_indices.shape[1]} != "
                f"indexer output width {self.indexer.output_width}")
        self.index_group = group
        self.hisparse_cache = group.cache(0)
        self._exl3_ring = _make_ring(self, vllm_config)
        if self._exl3_ring is None:
            from . import octave
            octave.restore_shadow_tables(self.impl, vllm_config)
        if os.environ.get("EXL3_HISPARSE_PERSISTENT_STAGING", "1") != "0":
            _STAGING["max_rows"] = int(vllm_config.model_config.max_model_len)
            _install_persistent_staging()
        self.attn_backend = backend
        logger.info_once("exl3rocm: Qwen4 QSA main K/V in host memory through HiSparse (%s KV, %d-byte rows)",
                         self.kv_cache_dtype, _row_width(self) * self.kv_cache_torch_dtype.itemsize)

    def get_kv_cache_config(self, vllm_config):
        lc = orig_spec(self, vllm_config)
        if getattr(self, "index_group", None) is None:
            return lc
        from dataclasses import replace

        spec = replace(
            lc.spec,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
        )
        return replace(lc, spec=spec)

    def _run_qsa(self, hidden_states, positions, query, key, value, output, qkv=None, gate=None):
        if getattr(self, "index_group", None) is None:
            return orig_run(self, hidden_states, positions, query, key, value, output, qkv=qkv, gate=gate)
        return _run_hisparse(self, hidden_states, positions, query, key, value, output, qkv=qkv, gate=gate)

    @eager_break_during_capture
    def _run_hisparse(*args, **kwargs):
        return run_qsa_hisparse(*args, **kwargs)

    __init__._exl3_hisparse = True
    cls.__init__ = __init__
    cls.get_kv_cache_config = get_kv_cache_config
    cls._run_qsa = _run_qsa
