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
- [Memory](#memory)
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
| vision tower | bf16 (+0.84 GiB) | loaded unless `--language-model-only`; vLLM's `Qwen3VLProcessor` preprocesses images | loaded only in the `vision-16k` profile (`EXL3_TEXT_ONLY=0`) |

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

**Cached-memory trim** (`plugin.py`). Without expandable segments (see below), memory freed after long prefills
stays in the caching allocator: per-chunk temporaries grow with the context and a larger request cannot reuse
smaller cached segments. At 56k tokens that was +0.68 GiB reserved for +0.16 GiB allocated. After each step, if
more than `EXL3_TRIM_CACHED_MB` (default 256) is cached but unused, the plugin releases it. The check reads
host-side counters only.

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
- `octave_k3v4` KV holds more tokens per byte (78,336 tokens in a 576 MiB pool, vs 41,672 for fp8) but peaked higher
  (a 45k-token prompt at a 49k context crossed the 15,900 MiB card limit the test watchdog enforces) and decoded slower
  (48-73 tok/s over two runs, vs 77-81 tok/s for fp8). fp8 is the default.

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

**Memory outside the torch allocator.** About 0.9 GiB of the server's VRAM is not in torch's allocator. It breaks
down into the HIP context and code objects (~300 MiB), allocations made during the first profiling pass (~300 MiB),
GDN kernels' first-call allocations (~190 MiB), the `Exl3Experts` pointer tables and GEMV parameter blocks (~60 MiB)
and ROCr's per-queue scratch (~140 MiB, now capped, see finding 7). The per-step spike that grows with context is
two overlapping steps under async scheduling plus ~190-250 MiB of torch prefill temporaries; no non-torch buffer
grows with context.

16 GB profiles (`serve-qwen4.sh`; fp8 KV, one sequence, 1,024-token prefill chunks, no prefix caching, 32 MiB
scratch limit). "Peak" is the server's own VRAM (card peak minus the desktop baseline) with the prompt shown.

| profile | context | KV pool | KV tokens | peak | decode | prefill |
|---|---:|---:|---:|---:|---|---|
| `36k` (default) | 36,864 | 576 MiB | 41,672 | **14,722 MiB** (34,893-token prompt) | 78-80 tok/s | 1,518 tok/s at 34.9k; 1,331-1,350 at 3.5k |
| `48k` | 49,152 | 672 MiB | 50,846 | **14,954 MiB** (48,841-token prompt); 14,550 with 3.5k prompts | 70-80 tok/s; 78 through the server | 1,527 tok/s at 48.8k; ~1,350 at 3.5k |
| `32k` | 32,768 | 512 MiB | 35,888 | 14,787 MiB (31,406-token prompt, measured before the scratch limit and capture sizes) | 79-80 tok/s | 1,480 tok/s at 31.4k |
| `mtp1-16k` | 16,384 | 480 MiB | 18,311 | **14,872 MiB** (server, 3.5k prompts) | 83-90 tok/s offline, 82 through the server | ~1,330 tok/s at 3.5k |
| `vision-16k` | 16,384 | 336 MiB | 18,904 | **15,085 MiB** (server, with an image) | 78 tok/s through the server | |

The prefill figures are for the second long prompt after start; the first ran at 1.1-1.3k tok/s while kernels
compiled. The `vision-16k` profile only fits while the desktop uses about 0.8 GiB of VRAM or less: one run next to a
787 MiB desktop crossed the 15,900 MiB card limit the test harness enforces. Earlier measurements without the
scratch limit: 40,960 tokens (640 MiB pool) peaked at 15,100 MiB and 57,344 tokens (800 MiB) at 15,321 MiB.

## Open issues

- **Vision accuracy.** Through the server, a test image with a red square and a blue circle was described with
  both shapes right plus a green triangle that is not in the image, in all three runs. Whether that is the quant,
  the image preprocessing or the plugin has not been checked.
- **Context with vision or MTP.** Both only fit at 16k (MTP-2 at 8k). The memory outside the torch allocator is now
  accounted for (above); what is left to win is mostly the first-profiling-pass and GDN first-call allocations.
- **torch.compile path.** vLLM main's default (torch.compile with piecewise graphs) still needs about 1 GiB more and
  was not investigated; the profiles use `VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
- **Concurrency and prefix caching.** The profiles run one sequence without prefix caching; neither has been
  sized or validated for this model.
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
