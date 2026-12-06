# Qwen4-35B-A3B EXL3 on vLLM main (gfx1201): technical notes

How [Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB) (revision
`7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5`), an EXL3 quant of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
runs in vLLM main (commit `7f302bd2a97bb2d2ad904207a5729c855963070f`) on an RX 9070 XT (gfx1201, 16 GB) through the
`exl3rocm` plugin. All numbers were measured on 2026-12-06/07 on one card that also drives a desktop (550-790 MiB
of VRAM in use by the desktop during the measurements, subtracted from the "server peak" figures; the card reports
16,304 MiB). They come from single runs, so expect a few percent of noise.

- [Architecture mapping](#architecture-mapping)
- [Plugin pieces](#plugin-pieces)
- [Findings](#findings)
- [Octave KV cache](#octave-kv-cache)
- [Memory](#memory) and [16 GB profiles](#16-gb-profiles)
- [Open issues](#open-issues)
- [Standalone exllamav3 path](#standalone-exllamav3-path)

## Architecture mapping

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) is a hybrid MoE model: 40 decoder
layers, hidden size 2,048, of which every fourth is full attention (10 layers, with a QSA sparse indexer,
budget 2,048 tokens) and the rest Gated DeltaNet linear attention (30 layers). Every layer has 256 routed experts
(top 8, intermediate size 512) plus a gated shared expert (512), and the residual stream is a 4-way
hyper-connection (low rank 256). Layer 1 also has a PLE (per-layer embedding) block fed by a hashed 3-gram
table. There is one MTP layer and a vision tower.

vLLM support for the model came with [vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659) ("Add Qwen4
MoE"). vLLM maps `qwen4_moe` to its `Qwen4ExpConfig` and on ROCm builds the model from
`vllm/models/qwen4_exp/amd/{model,mtp}.py`. Hyper-connections, GDN (FLA), QSA attention, the indexer and the PLE
gather are Triton on that path, so nothing in it is CUDA-only on gfx1201. The AITER / FlyDSL paths (including
`--monokernel`) need CDNA and stay off. What vLLM cannot do by itself is load EXL3 weights; the plugin
supplies that.

| part | checkpoint (EXL3 quant) | vLLM main (ROCm path) | plugin |
|---|---|---|---|
| routed experts (40 layers x 256) | EXL3 `mcg` codebook, gate / up / down at 2 / 2 / 4 bits (2.67 bpw) | `FusedMoE` with a quant method | `Exl3MoEMethod` over `moe_ops.Exl3Experts` (below) |
| shared expert, attention, GDN projections, QSA indexer, PLE projections | EXL3 6 bpw | linear layers, some merged (`in_proj_qkvz`, `qkv_proj`, shared `gate_up`) | per-checkpoint-tensor EXL3 linear method (as for Qwen3.8); PLE `key_proj` + `value_proj` registered as fused `kv_proj` |
| hyper-connection `input_mix_weight_down` / `_up` (80 sites) | EXL3 8 bpw | built with `quant_config=None`; `down` is merged with the dense `block_inject_weight` plus padding rows | dequantized to dense fp16 while loading (below) |
| PLE n-gram table | 128 shards x [1,250,028 x 128] bf16 = 38.15 GiB | `EngramConfig.cpu_offload=True`: pins the whole table in host RAM | served from the checkpoint files through the page cache (below) |
| input embedding | bf16 [248,320 x 2,048] (0.95 GiB as fp16) | GPU tensor | pinned host memory read through UVA (below) |
| `lm_head` | EXL3 6 bpw | `ParallelLMHead` | EXL3 linear method |
| MTP layer | EXL3, experts 2 / 2 / 3 bits; checkpoint prefix `mtp.layers.40.*` | `amd/mtp.py` | key remap (subtract `num_hidden_layers`), shared embedding / lm_head placeholders |
| vision tower | bf16 (+0.84 GiB) | loaded unless `--language-model-only`; vLLM's `Qwen3VLProcessor` preprocesses images | loaded only in the `vision-32k` profile (`EXL3_TEXT_ONLY=0`) |

Smaller fixes in `plugin.py`: the checkpoint's config has `"seed": null`, which vLLM's ROCm PLE layer passes to
`int()`, so the plugin sets 1234 (the seed only derives the PLE layer multipliers, which the checkpoint stores
and loading overwrites); MoE shared experts run on the main stream (below); and the tokenizer falls back to the
checkpoint's `tokenizer.json`. The checkpoint names `Qwen4Tokenizer` but ships neither `tokenization_qwen4.py` nor
`processing_qwen4.py`, so when `tokenizer_class` is `Qwen4Tokenizer` and the `.py` file is missing, the plugin loads
`tokenizer.json` as a fast tokenizer. The launchers still pass `--tokenizer-mode hf`: vLLM's default `qwen4`
tokenizer mode rejects chat requests ("requires native chat encoding").

## Plugin pieces

**EXL3 FusedMoE method** (`exl3rocm/moe_ops.py`, used by `Exl3MoEMethod` in `plugin.py`). Each expert is three
EXL3 tensors, stacked per layer as `[E, ...]` so vLLM's expert loader can copy expert `e` into row `e`. The
forward takes vLLM's router output (top-k ids and fp32 weights) and returns the weighted routed sum; vLLM adds
the shared expert. There are two paths, both built only from kernels the ROCm fork runs on gfx1201:
- small M (decode, short chunks): tokens in chunks of up to 128 expert slots, gate and up in one multi-matrix
  GEMV launch when they fit (two otherwise), SiLU-mul, down GEMV in fp32, then a batched multiply with the router
  weights. No host syncs and
  no allocations, so it is captured in CUDA/HIP graphs and replays bit-identically. 0.11 ms per layer at M=1.
- large M (eager prefill, M > 192 by default, `EXL3_MOE_LARGE_M`): assignments sorted by expert, experts grouped,
  each group reconstructed to fp16 and multiplied with batched GEMMs. One host sync for the per-expert counts.
  The two paths break even at about M = 200.

Relative error against an fp32 reference is at most 9.8e-4 (layer 0 and the MTP layer). The fork's fused
`exl3_moe` kernel is not used: the fork itself steers gfx12 away from it and its barriers assume co-residency.
The extension's GEMV parameter block is one per device, so the plugin keeps the shared expert on the main
stream (vLLM may otherwise run it on an aux stream concurrently with the routed experts, and the two would race
on that block).

**Hyper-connection dequant transform** (`exl3rocm/qwen4.py`). vLLM merges `input_mix_weight_down` with the dense
`block_inject_weight` and padding rows into one unquantized parameter, so these groups cannot stay EXL3.
`dequant_hc_weights` runs as a weights transform from the quantization config's checkpoint weight mapper. It
turns each `trellis` / `suh` / `svh` / `mcg` group into a dense `<base>.weight` before vLLM's name mapping, so the
model's own stacked-parameter rules apply unchanged. It is idempotent and buffers groups that span checkpoint
files. Relative error against the fork's reconstruction is 4.6e-4. Cost: about 0.65 GiB of fp16 instead of
about 0.33 GiB of EXL3.

**Page-cache n-gram table** (`exl3rocm/qwen4_ngram.py`). vLLM's ROCm default pins all 38.15 GiB of the table in
host RAM. Its disk-offload class is CUDA/XPU-only, and it reads rows with one Python `os.preadv` per row (a
4,096-token step needs 65k rows). The plugin rebinds the PLE layer's pinned-table class to one that allocates
nothing. Its weight loader records each shard's file and byte offset and drops the tensor. Before every forward
or graph replay (never inside capture), it hashes the step's n-gram ids on the GPU with vLLM's own kernel, runs
`torch.unique` (one host sync, unavoidable because decode ids hash tokens just sampled on the GPU), gathers the
unique rows on the CPU from read-only mmaps of the checkpoint files, does one async H2D copy and expands them
into a staging buffer at a fixed address. The forward's custom op returns a view of that buffer, so captured
graphs replay correctly. A warm 4k-token gather takes about 2 ms and a decode step about 80 µs. The rows stay
in the page cache, which the kernel can reclaim, and nothing is pinned. If the patch cannot be installed, the
pinned class refuses to load rather than pin 38 GiB. `EXL3_PLE_MMAP=0` turns the page-cache table off, and
`EXL3_ALLOW_PINNED_PLE=1` then lets vLLM's pinned class load.

**Host input embedding** (`HostEmbeddingMethod` in `plugin.py`). The fp16 embedding table (0.95 GiB) lives in
pinned host memory and the GPU reads it through a UVA view, the way exllamav3 keeps it on the host. A step reads
only its tokens' rows over PCIe (4 KiB each) without a host sync, and the view's address is fixed, so the lookup
is safe in captured graphs. It saved 966 MiB of VRAM. On by default for Qwen4 (`EXL3_HOST_EMBEDDING=0/1`
forces it).

**QSA logits buffer** (`install_qsa_logits_buffer` in `qwen4.py`). The QSA indexer's paged scoring allocates fp32
logits of `[chunk rows, context / 4]` per call, 47 MiB per step at 48k. Each prefill step asks for a slightly larger
block than the cached ones, so the caching allocator mapped a new segment every step or two (+330 MiB reserved over a
48k prefill). Eager prefill calls now take a view of one persistent buffer sized for the largest call
(`max_num_batched_tokens x max_model_len / 4`, capped at vLLM's 128 MiB chunk limit: 36 MiB at 36k, 48 MiB at
48k, 72 MiB at 72k). Decode and captured calls are unchanged. `EXL3_QSA_LOGITS_BUFFER=0` turns it off.

**Octave exact-window tables** (`exl3rocm/octave.py`). With an Octave KV cache, every QSA layer keeps fp16 shadow
tables sized upstream for 256 sequences, ~36 MiB per layer whatever the context; the module sizes them by
`max_num_seqs` (details and switches in [Octave KV cache](#octave-kv-cache)).

**Cached-memory trim** (`plugin.py`, off by default). Without expandable segments (see below), memory freed after
long prefills stays in the caching allocator. `EXL3_TRIM_CACHED_MB=<MiB>` releases it after any step that leaves
more than that much cached but unused. It used to default to 256. With the QSA buffer, reserved memory no longer
grows with context, and each trim had a cost: after a trim, every later prefill step left another 4 MiB of VRAM
outside the torch allocator (+390 MiB over two 48k prefills). No HSA allocation call is involved and the cause is
unknown. Trimming also cost 4% prefill at 21k.

## Findings

These are not specific to Qwen4 and may save others time.

**1. `block_reduce_sum_broadcast_f` lane-0 bug (exllamav3, all AMD GPUs).** In `exllamav3_ext/reduction.cuh`, the
final step of the block reduction has every lane of warp 0 store its value to `shared[0]`. On NVIDIA the
surviving write happens to be lane 0's, which holds the full sum; on RDNA it is the last lane's partial sum. The
reduction backs `add_sigmoid_gate_proj` (`z += x * sigmoid(y @ w)`), which `BlockSparseMLP` uses to merge the
gated shared expert whenever a batch has at most 32 rows, that is every decode step and every short prefill
chunk. On AMD the gate was therefore garbage and MoE layer outputs were 20-40% off; the model still produced
plausible text for a while, which made it hard to spot. The fix is one line:

```diff
-        shared[0] = v;
+        if (lane_id == 0) shared[0] = v;
```

It is [`vllm_plugin/patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch`](../vllm_plugin/patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch),
verified standalone for 32- to 1,024-thread blocks. It affects every MoE model in the fork that uses the gated
shared expert (Qwen3.5 / Qwen3.8-Next / Qwen4). For extensions built without the patch, `tools/qwen4_moe_compat.py`
replaces the op with a torch implementation.

**2. Expandable segments corrupted live weights.** The fork turns on PyTorch's `expandable_segments` allocator
option at import unless `PYTORCH_CUDA_ALLOC_CONF` is set (`EXL3_EXPANDABLE_SEGMENTS=0` opts out). With the ROCm
torch builds used here, releasing memory then overwrote weights that were still in use. A checksum watch over
all 93,192 weight tensors of the standalone Qwen4 model found 5 EXL3 `trellis` tensors changed (for example
`layers.0.linear_attn.in_proj_qkv.trellis`) right after the first `torch.cuda.empty_cache()`, and the next forward
crashed in the MoE router (`bincount only supports 1-d non-negative integral inputs`). With
`EXL3_EXPANDABLE_SEGMENTS=0`, three forwards with `empty_cache()` between them changed nothing. On the vLLM 0.28
route, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` had already caused a GPU memory-access fault. Every
launcher in this repo now turns the option off (`tools/serve.py` too, unless you set `PYTORCH_CUDA_ALLOC_CONF`
yourself). Whether the Qwen3.8 standalone path was affected has not been checked, but the mechanism is generic.

**3. torch 2.14 needs C++20 for extensions.** torch 2.14's headers use `operator<=>` and `std::strong_ordering`,
and the fork's `setup.py` pins `-std=c++17`, so the extension does not compile against it.
`vllm_plugin/tools/build_ext_native.sh` switches the flag to `-std=c++20` when torch is 2.14 or newer; the
kernels needed no other change.

**4. Building vLLM main natively on a ROCm 10.2 host with the torch 2.14.0+rocm7.2 wheels.** vLLM main's
build-system pins torch 2.14.0. The build hit three blockers, all handled by
`vllm_plugin/tools/build_vllm_main.sh`:
- **hipFile:** torch's `LoadHIP.cmake` requires a `hipfile` CMake package when ROCm is 7.14 or newer, and the host's
  ROCm 10.2 SDK does not ship hipFile. Neither torch's exported targets nor vLLM use it, so an empty package
  satisfies `find_package` (`vllm_plugin/native/cmake-stubs/hipfile`).
- **hipSPARSELt:** torch_hip's exported link interface names `roc::hipsparselt`, which the host SDK lacks
  (CMake error in torch's `Caffe2Targets.cmake`). torch ships its own `libhipsparselt.so` and vLLM never calls it,
  so an empty `INTERFACE IMPORTED` target is enough (`cmake-stubs/hipsparselt`). Both are passed with
  `-Dhipfile_DIR` / `-Dhipsparselt_DIR` in `CMAKE_ARGS`.
- **amdsmi:** vLLM's ROCm platform imports the `amdsmi` Python package. The host has it only in the system
  Python's site-packages (a different Python version than the venv's 3.12), and there is no PyPI release for this
  ROCm. The bindings are pure Python over `libamd_smi.so` (ctypes), so the build script packages the host's copy
  with the `pyproject.toml` from vLLM's `tools/vllm-rocm/amdsmi/` and installs it into the venv; the library
  itself resolves through the dynamic linker.

The result reports torch `2.14.0+rocm7.2` (HIP 7.2.53211) and vLLM `0.35.0rc1.dev340+g7f302bd2a.rocm102`. Mixing the
host's ROCm 10.2 compiler with the wheel's ROCm 7.2 runtime worked for vLLM's kernels and the fork's extension.
The vLLM compile took 686 s at `MAX_JOBS=8`.

**5. btrfs zstd compression makes the first requests slow.** The PLE table is read as random 4 KiB rows from
the checkpoint files. On btrfs with `compress=zstd` (the test machine's mount default), a row that is not in the
page cache costs a read and decompression of the compressed extent around it, so the first requests after a start,
which touch many new rows, are slow. A cold server (page cache dropped for the checkpoint), first round of requests,
on the compressed vs an uncompressed copy of the same files:

| request | compressed | uncompressed |
|---|---:|---:|
| 3,521-token prompt + 200 tokens | 9.46 s | 6.65 s |
| first tool call (201-token prompt, 26 tokens) | 4.67 s | 0.90 s |
| first 300-token decode (including its prefill) | 51.5 tok/s | 66.9 tok/s |

The second round is the same on both (~5.1 s for the long request, ~78 tok/s), and so is the model load time
(17.2-17.5 s cold), because the GPU weights are read sequentially. A restart on the compressed copy without dropping
the page cache was just as slow in its first round (9.78 s for the long request), so a warm cache does not reliably
hide it. The fix is to store the checkpoint uncompressed: on btrfs, create the directory with `chattr +m` (no
compression for files created in it) and download into it, or copy an existing download into it (the attribute
does not rewrite existing files). The standalone runs saw the same effect: their first 3,510-token prefill took
31-33 s (107-115 tok/s) against 2.1 s (about 1.7k tok/s) for the repeat, though that also included first-use
kernel compilation.

**6. MTP was slow because the multi-row GEMV is mul1-only.** MTP verify steps run the target model on 2-4 rows
(one per draft token plus one). The fork's multi-row GEMV only supports the `mul1` codebook, and this checkpoint
uses `mcg`, so every verify-step linear layer fell back to reconstructing its full fp16 weight and running a dense
GEMM, including the 248k-row `lm_head`. In a profile, `reconstruct_kernel` plus hipBLASLt took about 55% of GPU
time, and MTP-1 decoded at 41-58 tok/s against ~80 without MTP. `ops.py` now runs the single-row GEMV once per row
for 2-4 rows (`EXL3_ROWWISE_MAX`, default 4), which is bitwise equal to the M=1 path. MTP-1 now decodes at 83-90
tok/s offline and 82 tok/s through the server, with 74-78% of drafts accepted (mean acceptance length 1.72-1.78).
MTP-2 fits only at 8k context (per-position acceptance 0.846 / 0.436, 72-79 tok/s), and MTP-3 did not fit at 8k.
The MTP head adds 0.31 GiB of weights (model load 12.68 vs 12.37 GiB). Any `mcg` checkpoint served with MTP or with
small batches through the fork's multi-row GEMV is affected the same way.

**7. Smaller things.**
- vLLM main's default for this model on ROCm is torch.compile with piecewise graphs, which needed about 1 GiB more
  and did not fit. `VLLM_USE_BREAKABLE_CUDAGRAPH=1` (eager code, breakable CUDA graphs) fits, and all the numbers here
  were measured with it.
- **ROCr scratch.** ROCr reserves about 140 MiB of scratch memory per queue. `HSA_SCRATCH_SINGLE_LIMIT=33554432`
  (32 MiB) saves about 110 MiB of server VRAM with no measurable speed loss; `0` saves about 150 MiB but cut decode
  to 59-69 tok/s. Every Qwen4 profile sets the 32 MiB limit.
- **Graph capture sizes.** With one sequence and no MTP, graphs are only ever replayed at batch size 1, so the text
  and vision profiles pass `--compilation-config '{"cudagraph_capture_sizes":[1]}'` (56 MiB less graph memory). The
  MTP profile keeps vLLM's sizes, since its verify steps run several rows.
- `TORCH_BLAS_PREFER_HIPBLASLT=0` saved no memory and slowed decode.
- A first `octave_k3v4` attempt (2026-12-06, before the table sizing and the QSA buffer) crossed the 15,900 MiB
  watchdog line with a 45k-token prompt at 49k context and decoded at 48-73 tok/s. Octave is now the default KV
  cache; see the next section for what changed.

## Octave KV cache

The profiles use vLLM main's Octave KV cache (`--kv-cache-dtype octave_k3v4`; upstream design notes in
`vendor/vllm-main/docs/design/rocm_octave.md` after the build). It is part of vLLM, not of this plugin; the plugin
only resizes two of its tables.

**Format.** One 248-byte slot per token and KV head (3.88 bits per value). K is split into four 64-dim blocks,
each rotated (random signs, then a Walsh-Hadamard transform) and scaled on its own: the block holding the 64
rotary dims gets 4-bit codes, the three NoPE blocks 3-bit codes. V is rotated as one 256-dim block with 4-bit
codes. The 3-bit codes index an eight-level codebook (hence the name). The format needs head size 256 with 64 rotary dims
(`partial_rotary_factor = 0.25`), which is Qwen4's attention shape.

**Why it works with QSA.** Qwen4's full-attention layers use QSA: an indexer scores the context and decode attends
to a selected subset of positions. On RDNA4, vLLM's QSA backend for Qwen4 (`vllm/models/qwen4_exp/amd/qsa.py`) has
native packed sparse-attention kernels that read the selected positions straight from the Octave cache, and its
dense prefill kernels either stream the packed prefix or unpack it into a shared workspace, depending on chunk and
prefix size. The cache never has to be kept at full precision. The kernels keep the most recent 64 and the first 4
selected positions exact by reading them from fp16 shadow tables, so the local window and the attention sinks
are not quantized.

**Shadow tables and `octave.py`.** Upstream sizes those tables for 256 sequences: 16,384 window + 2,048 sink
entries of `[kv_heads, 2 x head_dim]` fp16 per QSA layer, about 36 MiB per layer and 0.35-0.4 GiB over the 10
attention layers plus the MTP layer, whatever the context length. They are direct-mapped by cache slot
(`entry = slot & (entries - 1)`, valid while its tag matches), and upstream documents them as lossy by design: "a
lost entry only means the token is read from the packed cache instead". `octave.py` wraps `Qwen4ExpQSAImpl.__init__`
and sizes them by `max_num_seqs`: window 32 x 64 entries per sequence (at least 2,048), sinks 64 x 4 per sequence
(at least 256), so 2,048 + 256 at one sequence. That keeps the last 64 tokens of a 1,024-token chunk collision-free.
Measured at 48k: peak 302 MiB lower (15,207 to 14,905 MiB), decode and recall unchanged. `EXL3_OCTAVE_TABLES=0`
keeps upstream's sizes; `EXL3_OCTAVE_WINDOW_ENTRIES` / `EXL3_OCTAVE_SINK_ENTRIES` set them (powers of two).

**Measurements** (offline engine, one sequence, capture size 1, 32 MiB scratch limit; recall test: five
four-digit codes hidden at 5-95% depth of a long prompt; "peak" is the server's own VRAM, card peak minus the
desktop baseline; logs in `experiments/0030-vllm-main`):

| run | KV pool | KV tokens | long prompt | peak | decode | prefill (long prompt) | recall | log |
|---|---:|---:|---:|---:|---|---:|---|---|
| fp8, 48k (before the memory round) | 672 MiB | 50,846 | 45,124 | 14,774 MiB | 72-73 tok/s | 1,504 tok/s | 5/5 | `oc_fp8_48k` |
| Octave, 48k, upstream tables | 672 MiB | 90,624 | 45,124 | 15,207 MiB | 72 tok/s | 1,742 tok/s | 5/5 | `oc_octave_k3v4_48k` |
| Octave, 48k, tables sized | 672 MiB | 90,624 | 45,124 | 14,905 MiB | 72 tok/s | 1,739 tok/s | 5/5 | `oc_k3v4_48k_tab_hc0` |
| Octave, 80k, upstream tables | 600 MiB | 92,026 | (killed) | > 15,221 MiB | | | | `oc_k3v4_80k_cap` |
| Octave, 88k, tables sized, no QSA buffer | 672 MiB | 103,915 | (killed) | > 15,119 MiB | | | | `oc_k3v4_88k`, `_notrim` |
| Octave, 64k, no QSA buffer | 550 MiB | 78,643 | 62,140 | 14,854-14,884 MiB | 71-72 tok/s | 1,719-1,732 tok/s | 5/5 | `oc_k3v4_64k`, `_b` |
| `64k` profile | 480 MiB | 68,812 | 62,140 | **14,431 MiB** | 72 tok/s | 1,744 tok/s | 5/5 | `oc_64k_safe` |
| `128k` profile | 900 MiB | 145,840 | 125,208 | **14,921 MiB** | 71-73 tok/s | 1,740 tok/s | 5/5 | `oc_k3v4_128k` |
| `160k` profile (`EXL3_HC_EXL3=down`) | 1,150 MiB | 192,416 | 154,816 | **14,928 MiB** | 70-71 tok/s | 1,689 tok/s | 5/5 | `oc_k3v4_160k_hc` |
| MTP-1, 32k, no QSA buffer | 384 MiB | 33,897 | 30,083 | 14,927 MiB | 86-91 tok/s | 1,656 tok/s | 5/5 | `oc_mtp1_32k` |
| `mtp1-64k` profile (`down`) | 600 MiB | 69,905 | 62,140 | **14,815 MiB** | 80-85 tok/s | 1,638 tok/s | 5/5 | `oc_mtp1_64k` |

The 80k and 88k runs were stopped by the test watchdog (card VRAM over 15,900 MiB) during the long prompt's
prefill. At 88k the QSA indexer's per-step logits (fp32, `[1,024, context / 4]`, 86 MiB per call at 88k) kept
mapping new allocator segments, which is what the [QSA logits buffer](#plugin-pieces) fixed; with it, 128k and
160k fit below the 88k run's peak. Rows marked "no QSA buffer" or "before the memory round" predate those
changes; the profile rows use the memory-round defaults (QSA buffer, no trim, host-side sort and unique).

**Quality.** The upstream design notes list Octave's quality evaluation (GSM8K, NLL over a 380k-token document)
as TBD. The checks here are the recall test above (5/5 at every length up to 155k tokens) and spot checks:
with greedy sampling, the short "why is the sky blue" answer is word for word the same as with fp8, and a
summary of a 3.5k-token document is worded differently from the fp8 one but correct; chat, tool calls and an image
request through the server (`vision-32k`) behaved normally.

**Speed vs fp8.** Same harness, current defaults, 48k profile, back to back (`ab_fp8.log`, `ab_octave_k3v4.log`):
fp8 decodes at 78-80 tok/s and Octave at 72.5-73 (about 8% slower), the same gap at a 23-token prompt as at 3.5k,
so it is a fixed per-step cost of the Octave attention path rather than cache reads. Prefill is faster with Octave
(1,642 vs 1,417 tok/s at 3.5k; 1,740 vs 1,504 at 45k). (An earlier side-by-side under the old defaults showed both
at 72-73: the cached-memory trim slowed fp8 then.) The `fp8-48k` profile is there for 8-bit KV.

## Memory

Estimated from the checkpoint layout (GiB): routed experts 10.15, other EXL3 and dense tensors 1.06, input
embedding 0.95 (fp16, now on the host), `lm_head` 0.36, hyper-connection matrices 0.65 (dense fp16). Text-only
13.16 with the embedding on the GPU; MTP adds 0.29 and the vision tower 0.83.

Measured:

| what | value |
|---|---:|
| model load, text-only, embedding on GPU | 13.27-13.32 GiB |
| model load, text-only, host embedding (profiles) | **12.37-12.38 GiB** |
| model load with the MTP head | 12.68 GiB |
| model load with the vision tower | 13.22 GiB |
| CUDA/HIP graph capture (vLLM's default sizes) | 0.28 GiB; 56 MiB less with capture size 1 only |
| startup with a warm page cache (server start to `Application startup complete`) | ~30 s |

**Memory outside the torch allocator.** About 0.6 GiB of the server's VRAM at steady state is not in torch's
allocator. Most of it is GPU code objects that are loaded into VRAM when a kernel is first used, and they stay
for the life of the process:

- libtorch_hip: 37 translation units, 233 MiB, before the changes below.
- hipBLASLt: 90 MiB at vLLM's handle setup, about 20 MiB more on the first prefill GEMM. A plain process uses
  the same amount.
- exllamav3_ext: 27 MiB.

The rest is hipBLASLt workspaces (3 x 25 MiB), exllamav3_ext buffers (20 MiB), the `Exl3Experts` pointer tables and
ROCr scratch (capped, see finding 7). These were found with an `LD_PRELOAD` shim over the HIP/HSA allocation and
code-object APIs that logs Python stacks (`experiments/0030-vllm-main/allocshim/`). Three avoidable loads now run
on the host or are skipped:

| what | VRAM | change | switch |
|---|---:|---|---|
| MoE prefill path: `torch.argsort` + `bincount` of the expert assignments | ~65 MiB | numpy on the host; this path already synced once | `EXL3_MOE_HOST_SORT=0` |
| PLE n-gram dedup: `torch.unique(return_inverse)` | ~37 MiB | `np.unique` on the host; same sync as before | `EXL3_PLE_HOST_UNIQUE=0` |
| vLLM's sampler warmup with `logprobs=5, prompt_logprobs=1` (`torch.topk`) | 26 MiB | warmup without logprobs; loads only if a request asks for logprobs | `EXL3_WARMUP_LOGPROBS=1` |

Together they cut loaded code objects from 377 to 296 MiB. The sampler's top-k/top-p sort (~64 MiB) is still
loaded. vLLM only uses its Triton top-k/top-p kernel on CDNA3/4, so gfx1201 falls back to `torch.sort`.

**Hyper-connection weights at EXL3 size** (`EXL3_HC_EXL3`, default `0`). The checkpoint stores the
hyper-connection matrices as 8-bit EXL3; by default they are dequantized to fp16 (0.65 GiB).
`EXL3_HC_EXL3=down` keeps `input_mix_weight_down` (256 of its 272 rows) as EXL3 and runs it with the fused-had
GEMV plus a small Triton dot kernel for the 16 dense inject and pad rows, which are written in place into the
merged output. The custom op `exl3rocm::linear_dense_tail` is graph-safe. Effect:

- About 155 MiB less weight memory and 300 MiB lower peak.
- Decode 3% slower (77-78 vs 80 tok/s), prefill 1.5% slower.
- Rel err 4.7e-4 against the dequantized weights.
- Greedy output differs by one or two words in the sky answer.

The first version used a hipBLASLt GEMM for the tail rows (48 us per call) and cost 21-23% decode.
`EXL3_HC_EXL3=all` also keeps `input_mix_weight_up` as EXL3. Its K=8 GEMV is 2x slower than the dense GEMM,
costing about 9% decode.

### 16 GB profiles

`serve-qwen4.sh` (one sequence, 1,024-token prefill chunks, no prefix caching, 32 MiB scratch limit, capture size 1
except MTP; memory-round plugin defaults). "Peak" is the server's own VRAM (card peak minus the desktop baseline,
788 MiB) with the prompt shown. "Desktop allowance" is 15,900 MiB, the line the test watchdog enforced on the
16,304 MiB card, minus the peak.

| profile | KV cache | context | KV tokens | `EXL3_HC_EXL3` | peak | desktop allowance | decode | prefill |
|---|---|---:|---:|---|---:|---:|---|---|
| `64k` (default) | Octave, 480 MiB | 65,536 | 68,812 | `0` | **14,431 MiB** (62k prompt) | 1,469 MiB | 72 tok/s | 1,744 tok/s at 62k |
| `128k` | Octave, 900 MiB | 131,072 | 145,840 | `0` | **14,921 MiB** (125k) | 979 MiB | 71-73 tok/s | 1,740 tok/s at 125k |
| `160k` | Octave, 1,150 MiB | 163,840 | 192,416 | `down` | **14,928 MiB** (155k) | 972 MiB | 70-71 tok/s | 1,689 tok/s at 155k |
| `mtp1-64k` | Octave, 600 MiB | 65,536 | 69,905 | `down` | **14,815 MiB** (62k) | 1,085 MiB | 80-85 tok/s (91 at 30k on a 32k run); mean acceptance length 1.80 | 1,638 tok/s at 62k |
| `vision-32k` | Octave, 300 MiB | 32,768 | 35,498 | `down` | **14,810 MiB** (server, image request) | 1,090 MiB | ~70 tok/s through the server (300 tokens incl. prefill) | |
| `fp8-48k` | fp8, 672 MiB | 49,152 | 50,846 | `0` | **14,545 MiB** (48.8k) | 1,355 MiB | 79-80 tok/s | 1,514 tok/s at 48.8k |

`vision-32k` was measured through the OpenAI server (`srv_oc_vis32k_hc`): the image request named all three
shapes and colors, and chat and tool calls worked. The 3.5k-token prefill runs at about 1.6k tok/s in every Octave
profile (1,330-1,350 with fp8).

Earlier fp8-only measurements (fp8 KV, same settings unless noted):

| setting | context | KV pool | KV tokens | peak | decode | prefill |
|---|---:|---:|---:|---:|---|---|
| fp8, 36k | 36,864 | 576 MiB | 41,672 | 14,443 MiB (34,893-token prompt; 14,722 before memory round 3) | 78-81 tok/s | 1,514 tok/s at 34.9k; 1,331-1,350 at 3.5k |
| fp8, 72k (offline) | 73,728 | 1,008 MiB | 82,944 | **14,901 MiB** (69,763-token prompt) | 79-80 tok/s | 1,514 tok/s at 69.8k |
| fp8, 32k | 32,768 | 512 MiB | 35,888 | 14,787 MiB (31,406-token prompt, before the scratch limit and capture sizes) | 79-80 tok/s | 1,480 tok/s at 31.4k |
| fp8, MTP-1, 16k | 16,384 | 480 MiB | 18,311 | 14,872 MiB (server, 3.5k prompts) | 83-90 tok/s offline, 82 through the server | ~1,330 tok/s at 3.5k |
| fp8, vision, 16k | 16,384 | 336 MiB | 18,904 | 15,085 MiB (server, with an image) | 78 tok/s through the server | |

With `EXL3_HC_EXL3=down`, the fp8 peaks are 14,135 MiB at 36k and 14,233 MiB at 48k, and decode runs at 77-78
tok/s. Memory round 3 measurements were made offline (`offline_mem.py`, fp8, capture size 1, 788 MiB desktop). The
prefill figures are for the second long prompt after start; the first ran at 1.1-1.3k tok/s while kernels
compiled. Earlier measurements without the scratch limit: 40,960 tokens (640 MiB pool) peaked at 15,100 MiB and
57,344 tokens (800 MiB) at 15,321 MiB.

## Open issues

- **Octave quality beyond recall.** Upstream has not published a quality evaluation yet, and the checks here are a
  recall test up to 155k tokens plus spot checks ([Octave KV cache](#octave-kv-cache)). A perplexity or task
  benchmark against fp8 on this checkpoint is still to do. Octave decode is ~8% slower than fp8 (73 vs 78-80 tok/s, a fixed
  per-step cost not yet profiled).
- **Vision only at 32k.** The vision tower costs 0.84 GiB, so `vision-32k` is the largest vision profile measured;
  it has been checked on one drawn test image (red square, blue circle, green triangle), described correctly.
- **Concurrency and prefix caching.** The profiles run one sequence without prefix caching; neither has been
  sized or validated for this model. The Octave tables would grow with `--max-num-seqs` (`octave.py`).
- **torch.compile path.** vLLM main's default (torch.compile with piecewise graphs) still needs about 1 GiB more and
  was not investigated; the profiles use `VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
- **Unexplained VRAM growth outside torch after `empty_cache`.** After `torch.cuda.empty_cache()` has released
  segments, every later prefill step leaves about 4 MiB more VRAM outside torch, and it is never returned. The
  cached-memory trim is off by default (`EXL3_TRIM_CACHED_MB=0`) for this reason; the cause is not known.
- **Compressed storage** (finding 5): avoid it rather than fix it.

## Standalone exllamav3 path

`tools/serve.py` (the single-user server on the ROCm fork's own runtime, see [STANDALONE.md](STANDALONE.md)) also
loads this checkpoint: when `config.json` names `Qwen4MoeForConditionalGeneration` it calls
`tools/qwen4_moe_compat.py`'s `register()`, which maps the new architecture name onto the fork's
`Qwen4ExpForConditionalGeneration` implementation (same tensor layout), dequantizes the 8-bit hyper-connection
weights at load, adapts the n-gram row width (128 instead of the fork's 160) and works around finding 1.
The served name then defaults to `qwen4-35b-a3b`; `--cache-size 32768` gives a 32k cache. That wiring is
covered by the CPU tests, but serving Qwen4 through the HTTP launcher has not been run yet.

Measured with the fork's generator directly (`experiments/0029`, 3,510-token prompt, greedy): decode 25-28 tok/s, warm prefill about 1.7k
tok/s; peak allocated 13,411 MiB with the default 8k cache and 13,934 MiB with a 32k cache. MTP decoded at
18.5 tok/s with 45 of 160 draft tokens accepted. The vLLM route is about 3x faster at decode. The standalone test
processes exited with a segmentation fault at interpreter shutdown, after finishing their work; this has not
been investigated.
