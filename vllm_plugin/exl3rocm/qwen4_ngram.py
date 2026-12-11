"""Qwen4 PLE n-gram table served from the checkpoint files on ROCm (vLLM main).

Why: Qwen4's PLE layer owns a 128 x [1,250,028, 128] bf16 n-gram table (38.15 GiB). On ROCm,
vLLM main picks Qwen4ExpPLEPinnedHostEmbedding by default (EngramConfig.cpu_offload=True). That
class pins all 38 GiB in host RAM, which is fragile on a 62 GB desktop. Its disk-offload class is
CUDA/XPU-only (rejected in config/engram.py, amd/ple_layer.py and amd/model_state.py). It also
reads rows with one Python os.preadv per row, which is too slow for prefill (4096 tokens x 16
heads = 65k rows per step).

What this does instead (install() patches two places, both only on ROCm):
  * amd/ple_layer.py: the module-global name Qwen4ExpPLEPinnedHostEmbedding, which
    Qwen4ExpNGramEmbedding.__init__ reads when cpu_offload=True, is rebound to
    Qwen4ExpPLEPageCacheEmbedding. That class allocates no table. Its weight_loader records each
    checkpoint shard's file and absolute byte offset (safetensors header + data_offsets, checked
    against the loader's tensor bytes) and drops the tensor. The rows stay in the .safetensors
    files, and the kernel page cache decides how much of the table is resident; that memory can
    be reclaimed and is never pinned.
  * amd/model_state.py Qwen4ExpModelState.prepare_inputs (which runs before every forward and
    graph replay, never inside capture) stages each step's rows the same way the nvidia
    stage_host_rows does: hash the n-gram ids on the GPU with the same Triton kernel and inputs
    the forward uses, run torch.unique on the GPU (one host sync, which is unavoidable: decode
    ids hash tokens that the previous step sampled on the GPU), copy the sorted unique ids to
    the host, gather those rows on the CPU from read-only mmaps of the checkpoint files, do one
    async H2D, and expand by the inverse map on the GPU into a staging
    buffer whose address never changes.
  * The forward is unchanged. Its custom op qwen4_exp_amd_ple_ngram_embedding calls
    embedding(ngram_ids), which here returns a view of the staging buffer. Under piecewise or full
    CUDA graphs that is a device copy from a fixed address, which captures and replays correctly
    because the staging H2D for this step is queued earlier on the same stream.

EXL3_PLE_MMAP=0 keeps vLLM's pinned table.
"""

from __future__ import annotations

import glob
import json
import mmap
import os
import re
import struct
import warnings
from dataclasses import dataclass

import numpy as np
import torch

# EXL3_PLE_HOST_UNIQUE=0: dedup each step's n-gram ids with torch.unique on the GPU (the old path)
_HOST_UNIQUE = os.environ.get("EXL3_PLE_HOST_UNIQUE", "1") != "0"
# EXL3_PLE_PREFETCH=0: gathers fault their cold rows in one at a time (ShardedRowSource._prefetch)
_PREFETCH = os.environ.get("EXL3_PLE_PREFETCH", "1") != "0"

ENV_ENABLE = "EXL3_PLE_MMAP"

_SHARD_NAME = re.compile(r"ngram_embedding\.(?:shard_\d+\.)?weight$")
_ST_DTYPE = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32",
             torch.float8_e4m3fn: "F8_E4M3", torch.uint8: "U8", torch.int8: "I8"}


# ---------------------------------------------------------------------------------------------
# Checkpoint-side row source (no vLLM imports; the standalone test uses this part directly)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorLoc:
    path: str
    name: str
    dtype: str
    shape: tuple
    start: int  # absolute byte offset of the tensor data in the file
    end: int


_headers: dict[str, dict[str, TensorLoc]] = {}


def read_safetensors_header(path: str) -> dict[str, TensorLoc]:
    """name -> TensorLoc. Data begins at 8 + header_len; data_offsets are relative to that."""
    path = os.path.realpath(path)
    locs = _headers.get(path)
    if locs is None:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        base, locs = 8 + n, {}
        for name, info in header.items():
            if name != "__metadata__":
                s, e = info["data_offsets"]
                locs[name] = TensorLoc(path, name, info["dtype"], tuple(info["shape"]), base + s, base + e)
        _headers[path] = locs
    return locs


class ShardedRowSource:
    """Gather rows of a row-sharded table that stays in its safetensors files.

    shards[i] = (path, absolute byte offset, rows). Every shard except the last has the same row
    count, so global row r lives in shard r // shard_rows. Each file is mmapped once (read-only,
    MAP_SHARED: no copy, no copy-on-write; the page cache decides residency) and exposed as an
    overlapping-window view win[b] = file[b : b + row_bytes]. One index_select then gathers rows at
    any byte offset of a file, so sorted ids are routed per run of consecutive shards that share a
    file (one call per run, straight into `out`), not per shard.
    MADV_RANDOM: a cold 256-byte row faults in its own page, not a 128 KiB read-around.
    """

    def __init__(self, shards: list[tuple[str, int, int]], row_bytes: int):
        if not shards:
            raise ValueError("no shards")
        self.row_bytes = rb = int(row_bytes)
        self.shard_rows = int(shards[0][2])
        if any(r != self.shard_rows for _, _, r in shards[:-1]) or shards[-1][2] > self.shard_rows:
            raise ValueError("all shards but the last must have equal row counts (last may be short)")
        self.num_rows = sum(int(r) for _, _, r in shards)
        self._paths = files = list(dict.fromkeys(p for p, _, _ in shards))
        self._maps, self._wins = [], []
        with warnings.catch_warnings():  # read-only buffer: nothing ever writes through these views
            warnings.simplefilter("ignore")
            for p in files:
                with open(p, "rb") as f:
                    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                mm.madvise(mmap.MADV_RANDOM)
                flat = torch.frombuffer(mm, dtype=torch.uint8)
                self._maps.append(mm)
                self._wins.append(flat.as_strided((flat.numel() - rb + 1, rb), (1, 1)))
        for p, off, rows in shards:
            if off + rows * rb > len(self._maps[files.index(p)]):
                raise ValueError(f"shard at {off} runs past the end of {p}")
        self._file_of_shard = torch.tensor([files.index(p) for p, _, _ in shards], dtype=torch.int64)
        self._shard_base = torch.tensor([int(o) for _, o, _ in shards], dtype=torch.int64)
        run_files, run_starts = [], []
        for i, (p, _, _) in enumerate(shards):
            if not run_files or files.index(p) != run_files[-1]:
                run_files.append(files.index(p))
                run_starts.append(i * self.shard_rows)
        self._run_files = run_files
        self._run_bounds = torch.tensor(run_starts[1:], dtype=torch.int64)
        self.threads = min(16, os.cpu_count() or 4)
        self._fds = [os.open(p, os.O_RDONLY) for p in files] if _PREFETCH else []

    def _prefetch(self, byte: torch.Tensor, cuts: list[int]) -> None:
        """Queue every row of a gather on the disk at once (async readahead) before reading any of them, so
        cold rows cost one disk latency instead of one each. Cold gathers: 96 rows (a DFlash2 N=5 verify step)
        12.8 -> 1.8 ms, 16k rows (a 1,024-token prefill chunk) 521 -> 187 ms. Warm rows add ~0.6 us each."""
        rb, adv, willneed = self.row_bytes, os.posix_fadvise, os.POSIX_FADV_WILLNEED
        for r, f in enumerate(self._run_files):
            fd = self._fds[f]
            for b in byte[cuts[r]:cuts[r + 1]].tolist():
                adv(fd, b, rb, willneed)

    def gather_sorted(self, uids: torch.Tensor, out: torch.Tensor) -> None:
        """uids: sorted, unique, contiguous int64 CPU. out: contiguous uint8 [>= U, row_bytes] CPU."""
        U = uids.numel()
        if U == 0:
            return
        if int(uids[0]) < 0 or int(uids[-1]) >= self.num_rows:
            raise IndexError(f"PLE row id out of range for {self.num_rows} rows")
        shard = uids // self.shard_rows
        byte = self._shard_base[shard] + (uids - shard * self.shard_rows) * self.row_bytes
        cuts = [0] + torch.searchsorted(uids, self._run_bounds).tolist() + [U]
        if self._fds:
            self._prefetch(byte, cuts)
        # vLLM workers usually run torch with 1 intra-op thread. For prefill-sized gathers, raise it
        # for the gather only: index_select's parallel_for then keeps many cold page faults in flight
        # (cold rows ~4x faster than 1 thread) and warm 65k-row gathers take ~1 ms instead of ~3 ms
        prev = torch.get_num_threads()
        if U >= 2048 and prev < self.threads:
            torch.set_num_threads(self.threads)
        try:
            for r, f in enumerate(self._run_files):
                i0, i1 = cuts[r], cuts[r + 1]
                if i1 > i0:
                    torch.index_select(self._wins[f], 0, byte[i0:i1], out=out[i0:i1])
        finally:
            if torch.get_num_threads() != prev:
                torch.set_num_threads(prev)

    def gather(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """Any-order ids (CPU int64) -> out[i] = row(ids[i]). Dedups, then expands on the CPU."""
        uids, inverse = torch.unique(ids.reshape(-1), sorted=True, return_inverse=True)
        rows = torch.empty((uids.numel(), self.row_bytes), dtype=torch.uint8)
        self.gather_sorted(uids, rows)
        torch.index_select(rows, 0, inverse, out=out[: ids.numel()])


def _maps_entry(ptr: int) -> tuple[str, int]:
    """(path, file offset) of a pointer from /proc/self/maps; ('', 0) if anonymous."""
    with open("/proc/self/maps") as f:
        for line in f:
            fields = line.split(maxsplit=5)
            lo, hi = (int(x, 16) for x in fields[0].split("-"))
            if lo <= ptr < hi:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - lo + int(fields[2], 16)
    return "", 0


def _rows_match(loc: TensorLoc, t: torch.Tensor) -> bool:
    rows, row_bytes = t.shape[0], (loc.end - loc.start) // max(1, t.shape[0])
    with open(loc.path, "rb") as f:
        fd = f.fileno()
        for r in sorted({0, rows // 2, rows - 1}):
            want = t[r].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            if os.pread(fd, row_bytes, loc.start + r * row_bytes) != want:
                return False
    return True


def locate_tensor(t: torch.Tensor, search_dirs: list[str]) -> TensorLoc:
    """Find the safetensors bytes that a loader-provided tensor came from.

    The quick path covers safetensors >= 0.4: get_tensor returns a view into its own mmap of the
    file, so /proc/self/maps gives the file and offset, which must equal header + data_offsets of
    a tensor with this size. Otherwise, try every shard-named tensor of the same shape and dtype
    in the checkpoint directories. Either way the file bytes must equal the tensor at 3 rows.
    """
    st = _ST_DTYPE.get(t.dtype)
    nbytes = t.numel() * t.element_size()
    cands: list[TensorLoc] = []
    if t.device.type == "cpu":
        path, off = _maps_entry(t.data_ptr())
        if path.endswith(".safetensors") and os.path.isfile(path):
            cands = [loc for loc in read_safetensors_header(path).values()
                     if loc.start == off and loc.end - loc.start == nbytes]
    if not cands:
        for d in search_dirs:
            for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
                cands += [loc for loc in read_safetensors_header(p).values()
                          if _SHARD_NAME.search(loc.name) and loc.shape == tuple(t.shape) and loc.dtype == st]
    matches = [loc for loc in cands if loc.dtype == st and _rows_match(loc, t)]
    if len(matches) != 1:
        raise ValueError(f"PLE shard {tuple(t.shape)} {t.dtype}: {len(matches)} matching safetensors tensors "
                         f"(searched {search_dirs}); page-cache serving needs the file-backed checkpoint")
    return matches[0]


# ---------------------------------------------------------------------------------------------
# vLLM side (built lazily: importing this module must not import vLLM)
# ---------------------------------------------------------------------------------------------

_EMB_CLS = None


def _embedding_cls():
    global _EMB_CLS
    if _EMB_CLS is not None:
        return _EMB_CLS
    from vllm.config import get_current_vllm_config
    from vllm.logger import init_logger
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEEmbedding,
        Qwen4ExpPLENvFp4EmbeddingMethod,
    )

    logger = init_logger("vllm.exl3rocm.qwen4_ngram")

    class Qwen4ExpPLEPageCacheEmbedding(Qwen4ExpPLEEmbedding):
        """PLE rows read from the checkpoint files per step; no table allocation."""

        supports_prefetch = False  # the forward takes the plain-lookup custom op

        def __init__(self, num_embeddings, embedding_dim, *, params_dtype, padding_size, prefix,
                     embedding_method, num_ngram_heads=1, max_total_tokens=0, data_parallel_rank=0,
                     reduce_results=True):
            if isinstance(embedding_method, Qwen4ExpPLENvFp4EmbeddingMethod):
                raise NotImplementedError("page-cache PLE serves single-plane (BF16/FP8) tables only")
            # A processed-weight cache could not rebuild this file-backed state
            embedding_method.supports_pre_processed_weights = False
            super().__init__(num_embeddings, embedding_dim, params_dtype=params_dtype,
                             padding_size=padding_size, prefix=prefix, embedding_method=embedding_method,
                             num_ngram_heads=num_ngram_heads, max_total_tokens=max_total_tokens,
                             data_parallel_rank=data_parallel_rank, reduce_results=reduce_results)
            if self.tp_size != 1:
                raise NotImplementedError("page-cache PLE needs ETP/TP = 1 (each rank would stage full rows)")
            self._heads = int(num_ngram_heads)
            self._max_tokens = int(max_total_tokens)
            # Rows are staged in the checkpoint's dtype (raw file bytes), which can differ from the model
            # dtype (bf16 table, fp16 model): the lookup op copies them into a params_dtype output, which
            # converts. Known once the first shard arrives; buffers are allocated in bind_file_shards.
            self._row_dtype = None
            self._row_bytes = None
            cfg = get_current_vllm_config()
            self._dummy = cfg.load_config.load_format == "dummy"
            model = cfg.model_config.model if cfg.model_config is not None else ""
            self._search_dirs = [model] if model and os.path.isdir(model) else []
            self._shards: dict[int, tuple[str, int, int]] = {}
            self._source: ShardedRowSource | None = None
            self._bound = False
            self._staging = None

        def allocate_embedding_weight(self, num_embeddings, embedding_dim, dtype):
            return torch.empty(0, embedding_dim, dtype=dtype)  # rows stay in the checkpoint files

        def _alloc_buffers(self, dev):
            n = self._max_tokens * self._heads
            w = self._row_bytes // 8
            # Graph inputs: allocated once before capture, fixed address for the whole run
            self._staging = torch.zeros((self._max_tokens, self._heads, self.embedding_dim),
                                        dtype=self._row_dtype, device=dev)
            self._staging_words = self._staging.view(-1, self.embedding_dim).view(torch.int64)  # [n, w]
            self._ids_dev = torch.zeros((self._max_tokens, self._heads), dtype=torch.int64, device=dev)
            self._rows_dev = torch.empty((n, w), dtype=torch.int64, device=dev)
            self._uids_host = torch.empty(n, dtype=torch.int64, pin_memory=True)
            self._rows_host = torch.empty((n, self._row_bytes), dtype=torch.uint8, pin_memory=True)
            if _HOST_UNIQUE:
                self._ids_host = torch.empty(n, dtype=torch.int64, pin_memory=True)
                self._inv_host = torch.empty(n, dtype=torch.int64, pin_memory=True)
                self._inv_dev = torch.empty(n, dtype=torch.int64, device=dev)

        def weight_loader(self, param, loaded_weight, checkpoint_start=None):
            if self._bound:
                raise RuntimeError("page-cache PLE does not support weight reload")
            if loaded_weight.dim() != 2 or loaded_weight.shape[1] != self.embedding_dim:
                raise ValueError(f"PLE shard shape {tuple(loaded_weight.shape)}")
            if self._row_dtype is None:
                self._row_dtype = loaded_weight.dtype
                self._row_bytes = self.embedding_dim * loaded_weight.element_size()
                if self._row_bytes % 8:
                    raise ValueError(f"PLE row of {self._row_bytes} bytes is not 8-byte aligned")
            if loaded_weight.dtype != self._row_dtype:
                raise ValueError(f"PLE shard dtype {loaded_weight.dtype} != first shard's {self._row_dtype}")
            start = 0 if checkpoint_start is None else int(checkpoint_start)
            if start in self._shards:
                raise ValueError(f"duplicate PLE shard at row {start}")
            loc = locate_tensor(loaded_weight, self._search_dirs)
            # Keep only (file, offset, rows), not the tensor, so the loader's mmap can be closed
            self._shards[start] = (loc.path, loc.start, int(loaded_weight.shape[0]))

        def bind_file_shards(self):
            # Called from Qwen4ExpPLEEmbeddingMethod.process_weights_after_loading (after loading and
            # before graph capture)
            if self._bound:
                return
            self._bound = True
            if self._row_dtype is None:  # no shards (dummy weights): stage zeros in the table dtype
                self._row_dtype = self.weight.dtype
                self._row_bytes = self.embedding_dim * self.weight.element_size()
            if self._staging is None:
                self._alloc_buffers(torch.device("cuda", torch.cuda.current_device()))
            if not self._shards:
                if not self._dummy:
                    raise RuntimeError(f"{self.prefix}: no PLE checkpoint shards were loaded")
                return  # dummy weights: staged rows stay zero
            pos, shards = 0, []
            for start in sorted(self._shards):
                if start != pos:
                    raise RuntimeError(f"PLE shards leave a gap or overlap at row {pos}")
                shards.append(self._shards[start])
                pos += shards[-1][2]
            if pos != self.org_vocab_size:
                raise RuntimeError(f"PLE shards cover {pos} of {self.org_vocab_size} rows")
            self._source = ShardedRowSource(shards, self._row_bytes)
            self._shards = {}
            logger.info("PLE table %s served from %d checkpoint shards via the page cache "
                        "(%.2f GiB, not allocated; staging %d tokens x %d heads)",
                        self.prefix, len(shards), pos * self._row_bytes / 2**30,
                        self._max_tokens, self._heads)

        def stage_rows(self, ids: torch.Tensor) -> None:
            """Outside the graph: fill staging[:N] with the rows of ids (GPU int64 [N, heads])."""
            n = ids.shape[0]
            if self._source is None:
                return
            if n > self._max_tokens:
                raise RuntimeError(f"PLE step of {n} tokens exceeds staging for {self._max_tokens}")
            if _HOST_UNIQUE:
                # dedup on the CPU: torch.unique on the GPU loads ~37 MiB of sort code objects into VRAM that
                # nothing else in a step needs (experiments/0030-vllm-main/qwen4_map.md, memory round 3)
                N = ids.numel()
                host_ids = self._ids_host[:N]
                host_ids.copy_(ids.reshape(-1))  # blocking D2H; also retires last step's H2D copies
                u_np, inv_np = np.unique(host_ids.numpy(), return_inverse=True)
                U = u_np.shape[0]
                host_uids = self._uids_host[:U]
                host_uids.numpy()[:] = u_np
                inv_host = self._inv_host[:N]
                inv_host.numpy()[:] = inv_np.reshape(-1)
                inverse = self._inv_dev[:N]
                inverse.copy_(inv_host, non_blocking=True)
            else:
                # torch.unique syncs the stream: the host waits for the previous step's sampled tokens
                uids, inverse = torch.unique(ids.reshape(-1), sorted=True, return_inverse=True)
                U = uids.numel()
                host_uids = self._uids_host[:U]
                host_uids.copy_(uids)  # blocking D2H; this sync also retires last step's H2D from _rows_host
            rows_host = self._rows_host[:U]
            self._source.gather_sorted(host_uids, rows_host)
            rows_dev = self._rows_dev[:U]
            rows_dev.copy_(rows_host.view(torch.int64), non_blocking=True)
            torch.index_select(rows_dev, 0, inverse, out=self._staging_words[: n * self._heads])

        def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
            # Runs inside captured graphs: a view of the fixed staging buffer, filled before replay
            return self._staging[: ngram_ids.shape[0]]

        def start_prefetch(self, ngram_ids):
            return None

        def finalize_prefetch(self, total_tokens):
            raise RuntimeError("page-cache PLE embedding does not support prefetch")

    _EMB_CLS = Qwen4ExpPLEPageCacheEmbedding
    return _EMB_CLS


def _stage_step(staged, input_ids, query_start_loc, ngram_context) -> None:
    """Compute this step's n-gram ids exactly as the forward will, then stage their rows."""
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
    try:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    except ImportError:  # older trees: no sync checker
        import contextlib
        gpu_sync_allowed = contextlib.nullcontext
    input_ids = input_ids.reshape(-1)
    n = input_ids.shape[0]
    with gpu_sync_allowed():
        for module, emb in staged:
            ids = emb._ids_dev[:n]
            # Same kernel and inputs as torch.ops.vllm.qwen4_exp_amd_ple_ngram_ids in the forward
            ple_ngram_ids(input_ids=input_ids, query_start_loc=query_start_loc, ngram_context=ngram_context,
                          layer_multipliers=module.layer_multipliers,
                          ngram_heads_vocab_sizes=module.ngram_heads_vocab_sizes,
                          ngram_heads_offsets=module.ngram_heads_offsets,
                          eos_token_id=module.eos_token_id, heads_per_ngram=module.heads_per_ngram,
                          output=ids)
            emb.stage_rows(ids)


def install() -> bool:
    """Patch vLLM main's ROCm Qwen4Exp PLE to serve the table from the page cache.

    Idempotent. Returns False and changes nothing when disabled (EXL3_PLE_MMAP=0), when not on
    ROCm, or when the vLLM tree has no matching classes.
    """
    if os.environ.get(ENV_ENABLE, "1") == "0":
        return False
    try:
        from vllm.platforms import current_platform
        if not current_platform.is_rocm():
            return False
        from vllm.models.qwen4_exp.amd import model_state as ms_mod
        from vllm.models.qwen4_exp.amd import ple_layer as ple_mod
        ms_cls = ms_mod.Qwen4ExpModelState
        ngram_cls = ple_mod.Qwen4ExpNGramEmbedding
        _ = ple_mod.Qwen4ExpPLEPinnedHostEmbedding, ms_cls.prepare_inputs
        emb_cls = _embedding_cls()
    except (ImportError, AttributeError):
        return False
    if getattr(ple_mod, "_exl3_ple_mmap", False):
        return True

    # (1) amd/ple_layer.py Qwen4ExpNGramEmbedding.__init__ chooses
    #     `Qwen4ExpPLEPinnedHostEmbedding if engram_config.cpu_offload else Qwen4ExpPLEDeviceEmbedding`
    #     by module-global lookup, so rebinding the name swaps the storage class. cpu_offload=False
    #     still gets the device table.
    ple_mod.Qwen4ExpPLEPinnedHostEmbedding = emb_cls

    # (2) amd/model_state.py: stage rows in prepare_inputs, as nvidia/model_state.py does
    orig_init, orig_prepare = ms_cls.__init__, ms_cls.prepare_inputs

    def __init__(self, vllm_config, model, *args, **kwargs):
        orig_init(self, vllm_config, model, *args, **kwargs)
        self._exl3_ple_staged = [
            (m, m.ngram_embedding) for m in model.modules()
            if isinstance(m, ngram_cls) and isinstance(getattr(m, "ngram_embedding", None), emb_cls)
        ]

    def prepare_inputs(self, input_batch, req_states):
        model_inputs = orig_prepare(self, input_batch, req_states)
        staged = getattr(self, "_exl3_ple_staged", None)
        # Capture uses prepare_dummy_inputs; never sync on a capturing stream regardless
        if staged and not torch.cuda.is_current_stream_capturing():
            _stage_step(staged, input_batch.input_ids, model_inputs["query_start_loc"],
                        model_inputs["ngram_context"])
        return model_inputs

    ms_cls.__init__ = __init__
    ms_cls.prepare_inputs = prepare_inputs
    ple_mod._exl3_ple_mmap = True
    return True
