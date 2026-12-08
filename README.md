# Qwen4-35B-A3B EXL3 on RDNA4 (vLLM main)

Local serving of **Qwen4-35B-A3B** as an EXL3 quant
([Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)) on a single
**AMD Radeon RX 9070 XT (gfx1201, 16 GB)** through vLLM main: an OpenAI-compatible server with reasoning,
tool calls, vision, **256k-token context**, and **~209 tok/s speculative decoding (up to ~298 tok/s on math / 276 tok/s on code)** on a 16 GB card that also drives a desktop.

## Highlights

- **Near-roofline RDNA4 decode (`0001`–`0010` kernel patches + Triton fusions):**
  - **Plain single-stream decode:** **129.3 tok/s** (`7.73 ms/step`, `12.10 GiB` weights) — combining RDNA4 issue-rate trellis decode (`0007`), fused 1-token shared+routed MoE (`0009`), mixed-width grouped GEMV (`0010`), INT8 hyper-connections (`hc_up` + single-kernel W8A16 `hc_down`), and fused QSA indexer prep.
  - **MTP-2 / MTP-3 speculative decoding:** **208.1–208.7 tok/s** overall (**255 tok/s code, 269 tok/s math**, `11.2–12.9 ms/step`, `12.46 GiB` weights) — powered by streaming-LDS heterogeneous multi-row GEMV (`MR=2/4/6/8/16`, `lm_head` at up to **610 GB/s**), fused shared+deduplicated-routed multi-token MoE (`0008`, cutting 13 MoE kernels/layer down to 4), and FP16 Triton GDN speculative decode.
  - **DFlash2 speculative decoding (`N=5`):** **198.7 tok/s** overall (**275.9 tok/s code, 298.2 tok/s math**, `14.74 ms/step`, `12.37 GiB` weights, `14,645 MiB` server peak) — quantizing all 33 dense drafter linears to single-kernel W8A16 G128 INT8 (-256 MiB VRAM, 3.8× faster drafter GEMMs), pruning `compute_candidates` to the target's draft vocabulary (`-0.74 ms/step`), and eliminating tap clones.
- **Full 256k context on 16 GB:** vLLM's Octave KV cache (`octave_k3v4`, 3–4 bits/value) with attention K/V kept in 2 GiB of pinned host RAM (vLLM HiSparse wired for AMD by this repo). Recall of five hidden vault codes is 5/5 at 250k tokens.
- **Fast follow-up turns:** prefix caching in all `*-host` profiles (~1.4 s to start a follow-up turn after a 250k-token conversation).
- **Default: vision + MTP-2 + 127k context** (`vision-mtp2-128k-host`): images, ~167 tok/s served decode, host K/V with prefix caching, ~1.3 GiB left for the desktop; `vision-mtp2-256k-host` runs the same at 253k with ~1.05 GiB left.
- **Vision & concurrency:** 1 MP images up to 256k context (`vision-256k-host`, streaming weights from pinned host RAM at ~1 s/image and ~10 MiB idle VRAM), and two parallel requests (`2x64k-host`, 151+ tok/s combined).
- **Checkpoint:** Mia-AiLab's upgraded quant of 2026-12-06 (KL to BF16 -20%; held-out perplexity -1.1%) with Qwen's updated MTP head of 2026-12-07 spliced in ([details](docs/QWEN4.md#checkpoint-upgrade-2026-12-08)).

This repository provides a vLLM plugin ([`vllm_plugin/`](vllm_plugin/README.md)) backed by custom gfx1201 HIP kernels atop a pinned ROCm port of ExLlamaV3 plus a native vLLM main build script for gfx1201. No weights or compiled binaries are distributed here.

### Performance Summary (RX 9070 XT 16 GB, `--bench-mtp 512`, `octave_k3v4`)

| Mode | Overall tok/s | Code (P1) | Math (P4) | Step Time | Weights | Server Peak | Desktop Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Plain `M=1`** | **129.3 tok/s** | 129.4 | 129.5 | 7.73 ms | 12.10 GiB | 14,388 MiB | 1,512 MiB |
| **MTP-2** (`2.34 tok/step`) | **208.1 tok/s** | 239.2 | 245.3 | 11.24 ms | 12.46 GiB | 14,860 MiB | 1,040 MiB |
| **MTP-3** (`2.70 tok/step`) | **208.7 tok/s** | **255.3** | **268.5** | 12.92 ms | 12.46 GiB | 14,861 MiB | 1,039 MiB |
| **MTP-4** (`2.99 tok/step`) | **199.8 tok/s** | 245.8 | 256.4 | 14.93 ms | 12.46 GiB | 14,948 MiB | 952 MiB |
| **DFlash2 `N=5`** (`2.93 tok/step`) | **198.7 tok/s** | **275.9** | **298.2** | 14.74 ms | 12.37 GiB | 14,645 MiB | 1,255 MiB |
| **DFlash2 `N=7`** (`3.07 tok/step`) | **174.1 tok/s** | 260.4 | 288.5 | 17.59 ms | 12.37 GiB | 14,857 MiB | 1,043 MiB |

*(Measured 2026-12-08 on vLLM commit `7f302bd` across 6 greedy prompts / 3,066 decode tokens with patches `0001`–`0010` and `EXL3_HC_EXL3=0`. Prompt processing: 1.4–1.7k tok/s. Full engineering breakdown in [docs/BANDWIDTH_OPTIMIZATION_PLAN.md](docs/BANDWIDTH_OPTIMIZATION_PLAN.md) and [docs/QWEN4.md](docs/QWEN4.md).)*

## Quickstart

Prerequisites:
- Linux with the `amdgpu` driver and access to `/dev/kfd` and `/dev/dri`.
- A ROCm SDK at `/opt/rocm` with `hipcc`, `rocm-cmake`, and the `amdsmi` Python bindings (tested with CachyOS/Arch ROCm 10.2 packages; PyTorch uses ROCm 7.2 wheels plus a native vLLM build).
- Git, Python 3, [uv](https://docs.astral.sh/uv/).
- Disk: ~25 GB for the build (venv + vLLM tree) plus 56 GB for the checkpoint (+0.8 GB optional for DFlash2). On btrfs, put models in an **uncompressed** directory (`chattr +m`; [why](#limits)).
- RAM: the 38 GiB n-gram table is mmap'd through the page cache rather than pinned; `*-host` profiles pin 2 GiB for host K/V (tested with 62 GB RAM).

```bash
git clone https://github.com/Luke458/qwen4-35b-exl3-rdna4.git
cd qwen4-35b-exl3-rdna4

# 1. Build vLLM main for gfx1201 into .venv-vllm, install the plugin, and build the kernel extension
#    (~25 min plus downloads; re-running skips finished steps; --check previews actions)
vllm_plugin/tools/build_vllm_main.sh

# 2. Download the tested checkpoint (56 GB) and Qwen's updated MTP head (0.35 GB), then splice the head in.
#    On btrfs, disable compression before downloading:
#    mkdir -p ~/models/qwen4-35b-a3b-exl3-16gb-mia && chattr +m ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
  --revision 550992c508ef102309bb4e80b0c2bc3053c1a780 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download turboderp/Qwen4-35B-A3B-exl3 mtp3.safetensors \
  --revision 09730264559e1fefd927d2b69dc8470a619619c7 --local-dir ~/models/qwen4-mtp-head
python3 vllm_plugin/tools/splice_mtp_head.py ~/models/qwen4-35b-a3b-exl3-16gb-mia \
  ~/models/qwen4-mtp-head/mtp3.safetensors ~/models/qwen4-35b-a3b-exl3-16gb

# Optional (for dflash2-* profiles): download the DFlash2 drafter (~0.8 GB)
uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir ~/models/qwen4-35b-a3b-dflash2

# 3. Serve (--list prints all profiles and desktop VRAM headroom)
./serve-qwen4.sh                 # default: vision-mtp2-128k-host (images, MTP-2, 127k context, prefix caching)
./serve-qwen4.sh mtp3-64k        # fastest all-round (~209 tok/s, 64k context)
./serve-qwen4.sh dflash2-16k     # fastest code & math (~276 code / 298 math tok/s)
```

`build_vllm_main.sh` clones vLLM at the pinned commit into `vendor/vllm-main`, builds `.venv-vllm` (torch 2.14.0+rocm7.2), compiles vLLM for `gfx1201`, and builds the patched kernel extension into `~/models/exl3ext-main`. After pulling new kernel patches under `vllm_plugin/patches/exl3-fork/`, re-run `build_vllm_main.sh`: it detects patch hash changes and rebuilds only the extension.

When the log prints `Application startup complete`, the endpoint is **`http://127.0.0.1:8000/v1`** with model ID **`qwen4-35b-a3b`** (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
python3 vllm_plugin/tools/bench_client.py --model qwen4-35b-a3b   # measure decode tok/s
```

Omit `chat_template_kwargs` to enable thinking (returned in the message's `reasoning` field). OpenAI `tools` return as `tool_calls`; `vision-*` profiles accept `image_url` content parts up to 1 MP. Exporting `VLLM_API_KEY` enables bearer auth.

## Serving Profiles

Run `./serve-qwen4.sh <profile>` (extra trailing flags pass straight to `vllm serve`; `./serve-qwen4.sh --list` prints the live table). **Desktop headroom** is `15,900 MiB − server peak` (leaving a safety margin below the 16,304 MiB card limit).

All profiles default to `EXL3_HC_EXL3=0`: quantizing hyper-connection `hc_up` (per-row INT8) and `hc_down` (single-kernel W8A16 G128 Triton WMMA) frees **~340 MiB** over FP16 (~160–180 MiB smaller than old `EXL3_HC_EXL3=down`) while running faster across `M=1..8` (+0.0015 nats PPL over 24,356 tokens).

**Recommended starting points:**
- `vision-mtp2-128k-host` (default): **all features** — 1 MP images, MTP-2 (**~167 tok/s** median served decode), 130,048-token context with K/V in 2 GiB pinned host RAM, prefix caching (1.4–1.7 s follow-ups at 128k), 1,290 MiB desktop headroom.
- `vision-mtp2-256k-host`: the same at 259,072 tokens (258k-token needle 5/5, 180 s prefill), 1,050 MiB desktop headroom.
- `mtp3-64k`: **best all-round** — **208.7 tok/s** overall (255 code / 269 math), 64k GPU KV, 1,039 MiB desktop headroom.
- `mtp2-64k`: **lowest step latency** — **208.1 tok/s** overall (`11.24 ms/step`), strong even on low-acceptance creative prose.
- `dflash2-16k`: **fastest for code & math** — **198.7 tok/s** overall, **275.9 code / 298.2 math**, 1,255 MiB desktop headroom.
- `mtp2-128k-host`: **fast long context, text only** — MTP-2 + 128k context in 2 GiB pinned host RAM + prefix caching.
- `256k-host`: **maximum context with most headroom** — full 256k context, no MTP, prefix caching, 1,470 MiB desktop headroom.
- `vision-256k-host`: 256k context + 1 MP images (streamed GPU vision tower).
- `2x64k-host`: two concurrent requests (64k each, prefix caching).
- `64k` / `fp8-48k`: conservative GPU-only profiles with no HiSparse and maximum desktop headroom.

### Speculative Decode Profiles

| Profile | Context | Spec Method | KV Pool | Measured Decode (offline) | Server Peak | Desktop Headroom |
|---|---:|---|---|---|---|---:|
| `mtp3-64k` | 65,536 | MTP-3 (`[1,4]`) | Octave, 600 MiB GPU | **208.7 tok/s** (255 code / 269 math) | 14,861 MiB | 1,039 MiB |
| `mtp2-64k` | 65,536 | MTP-2 (`[1,3]`) | Octave, 600 MiB GPU | **208.1 tok/s** (239 code / 245 math) | 14,860 MiB | 1,040 MiB |
| `vision-mtp2-128k-host` *(default)* | 130,048 | MTP-2 (`[1,3]`) | Octave, 600 MiB GPU + 2 GiB host, PC | **166.5 tok/s served** + 1 MP images | 14,610 MiB | 1,290 MiB |
| `vision-mtp2-256k-host` | 259,072 | MTP-2 (`[1,3]`) | Octave, 720 MiB GPU + 2 GiB host, PC | **167.6 tok/s served** + 1 MP images | 14,850 MiB | 1,050 MiB |
| `mtp2-128k-host` | 130,048 | MTP-2 (`[1,3]`) | Octave, 600 MiB GPU + 2 GiB host, PC | 155.8 tok/s served | 14,610 MiB | 1,290 MiB |
| `dflash2-16k` | 16,384 | DFlash2 `N=5` INT8 (`[1,6]`) | Octave, 648 MiB GPU | **198.7 tok/s** (**276 code / 298 math**) | 14,645 MiB | 1,255 MiB |
| `dflash2-n7-16k` | 16,384 | DFlash2 `N=7` INT8 (`[1,8]`) | Octave, 829 MiB GPU | **174.1 tok/s** (260 code / 288 math) | 14,857 MiB | 1,043 MiB |
| `mtp4-32k` | 32,768 | MTP-4 (`[1,5]`) | Octave, 648 MiB GPU | **199.8 tok/s** (246 code / 256 math) | 14,948 MiB | 952 MiB |
| `mtp1-64k` | 65,536 | MTP-1 (`[1,2]`) | Octave, 600 MiB GPU | single-draft MTP | 14,705 MiB | 1,195 MiB |
| `mtp1-128k-host` | 131,072 | MTP-1 (`[1,2]`) | Octave, 440 MiB GPU + 2 GiB host, PC | single-draft MTP + 128k | 14,944 MiB | 956 MiB |

### Long-Context, Vision & Plain Profiles

| Profile | Context | KV Cache | Notes | Server Peak | Desktop Headroom |
|---|---:|---|---|---:|---:|
| `256k-host` | 262,144 | Octave, 540 MiB GPU + 2 GiB host, PC | Full context, 1.4 s follow-ups, 129 tok/s short | ~14,430 MiB | ~1,470 MiB |
| `vision-256k-host` | 262,144 | Octave, 540 MiB GPU + 2 GiB host, PC | Streamed GPU vision tower (~1 s / 1 MP image) | ~14,550 MiB | ~1,350 MiB |
| `2x64k-host` | 65,536 × 2 | Octave, 500 MiB GPU + 2 GiB host, PC | Two concurrent requests (151+ tok/s combined) | ~14,800 MiB | ~1,100 MiB |
| `64k` | 65,536 | Octave, 480 MiB GPU | **129.3 tok/s** plain decode, no HiSparse | ~14,270 MiB | ~1,630 MiB |
| `128k` / `160k` | 131k / 164k | Octave, 900 / 1,150 MiB GPU | GPU-only long context | ~14,765 MiB | ~1,135 MiB |
| `vision-32k` | 32,768 | Octave, 300 MiB GPU | Resident GPU vision tower | ~14,650 MiB | ~1,250 MiB |
| `vision-64k` / `128k` | 65k / 131k | Octave, 480 / 900 MiB GPU | CPU fp32 vision tower (~15 s / 1 MP image) | ~14,380–14,830 MiB | ~1,070–1,520 MiB |
| `fp8-48k` | 49,152 | fp8, 672 MiB GPU | 8-bit KV alternative to Octave | ~14,385 MiB | ~1,515 MiB |

*(PC = prefix caching enabled. All profiles use 1,024-token prefill chunks, breakable CUDA graphs, `HSA_SCRATCH_SINGLE_LIMIT=33554432`, `HIPBLASLT_WORKSPACE_SIZE=4096` and `EXL3_QSA_LOGITS_MIB=32`. Served decode = median of `bench_client.py`'s six 256-token greedy requests through the HTTP server; the offline `--bench-mtp` numbers above run without the API server. The three MTP-2 host profiles were measured 2026-12-09 with a near-full needle prompt, cached follow-ups, images and sampled requests; profiles measured before then now peak somewhat lower.)*

**MTP with HiSparse:** HiSparse's residency resolver keeps two words per selected row of every query row in 64 KiB of LDS. MTP-2 (3 query rows) fits only with its hot-row ring at 6,153 rows or fewer (`--attention-config '{"hisparse_config":{"device_buffer_size":6153}}'`, set by the `*mtp2host*` modes); MTP-3 and up do not fit at any ring size, so there is no MTP-3 host profile.

## Architecture & Key Optimizations

- **EXL3 RDNA4 Kernel Patch Series (`vllm_plugin/patches/exl3-fork/0001`–`0010`):**
  - `0001`–`0006`: Barrier-free `fdot2` GEMV core, multi-row verify GEMV, graph-safe fused Hadamards, AMD lane-0 block-reduction fix, and fused multi-row GEMV (`exl3_gemv_mr_fused`).
  - `0007`: RDNA4 issue-rate trellis decode (inline asm 16-bit codebook hash, `v_bfe_u32` bitfields, ping-pong software-pipelined trellis loads, VALU-only DPP Hadamard butterflies).
  - `0008`: Streaming-LDS heterogeneous flat-block `exl3_gemv_mr_fused` (`MR=2/4/6/8/16`, grid-aware streaming threshold, `0007` pipelining, up to **610 GB/s** on `lm_head`), plus graph-safe multi-token MoE expert deduplication (`exl3_mgemv_dedup`) and **fused shared+deduplicated-routed multi-token MoE** (`exl3_mgemv_dedup_shared`, 2 HIP launches for `T=2..8` with LDS `had_in`, on-the-fly SiLU-mul, completion-counter `had_out`, and streaming `5–8 KiB` LDS on `T >= 5`).
  - `0009` & `0010`: 1-token fused shared+routed MoE (`exl3_moe_shared_mgemv`) and 1-token mixed-width grouped GEMV (`exl3_gemv_groups`).
- **Triton & Plugin Decode Fusions (`vllm_plugin/exl3rocm/`):**
  - Single-kernel completion-counter Split-K W8A16 G128 INT8 Triton WMMA (`w8a16_linear.py`) backing both DFlash2's 33 dense linears and Qwen4's 81 `hc_down` layers (eliminating vLLM's `M >= 5` `swmmac_gemm` cliff and freeing ~430 MiB combined with INT8 `hc_up`).
  - Single-block `moe_route_dedup` (fusing router softmax/top-k with cross-token expert deduplication), FP16 ROCm Triton GDN speculative decode (`gdn_spec_decode.py`), fused QSA indexer prepare + `mul_sigmoid` gate (`qsa_indexer_fused.py`), draft-vocab pruned DFlash2 `compute_candidates` + zero-clone taps (`dflash.py`).
  - Every optimization ships with a `=0` environment kill switch and bitwise/perplexity verification (details in [`vllm_plugin/README.md`](vllm_plugin/README.md) and [`docs/BANDWIDTH_OPTIMIZATION_PLAN.md`](docs/BANDWIDTH_OPTIMIZATION_PLAN.md)).

## Limits

- **KV quality:** Measured against FP16 KV over 17k decode positions, `octave_k3v4` scores 0.016 mean KL (97.0% top-1 agreement) vs 0.010 (97.6%) for `fp8`. Use `fp8-48k` if you prefer an 8-bit cache.
- **INT8 hyper-connections:** Default `EXL3_HC_UP_INT8=1` + `EXL3_HC_DOWN_INT8=1` shifts 24,356-token perplexity from `4.3566` to `4.3632` (+0.15% / +0.0015 nats) while freeing ~340 MiB VRAM. Set `EXL3_HC_UP_INT8=0 EXL3_HC_DOWN_INT8=0` (or `EXL3_HC_EXL3=down`) to revert.
- **Concurrency & prefix caching:** Single active request except `2x64k-host`; prefix caching is enabled only in `*-host` profiles (HiSparse is experimental in vLLM main).
- **Desktop headroom:** Profiles leave ~950–1,630 MiB for other GPU apps (`vision-mtp2-256k-host`: 1,050 MiB); heavy browsers/games can still push past 16 GB.
- **Compressed storage:** Keep the 38 GiB mmap'd n-gram table uncompressed (`chattr +m` on btrfs before downloading) so cold random 4 KiB reads do not trigger zstd extent decompression.
- **Allocator:** Never enable `expandable_segments` (`PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`); it corrupts live weights on this ROCm build and the launcher refuses it.
- **32 GB cards (Radeon AI PRO R9700, same gfx1201):** Untested; the build should work unchanged with much larger GPU KV pools.
- Single GPU, loopback-bound by default; remote exposure requires TLS and access control.

## Documentation

- [Bandwidth optimization plan & benchmark log](docs/BANDWIDTH_OPTIMIZATION_PLAN.md): full Phase 1–4 roofline analysis, kernel microbenchmarks, perplexity checks, and end-to-end progression from 92 → 209 tok/s (298 tok/s math).
- [Plugin reference & environment switches](vllm_plugin/README.md): every module, fork patch `0001`–`0010`, Qwen3.8-27B profiles, and kill switches.
- [Qwen4 technical notes](docs/QWEN4.md): architecture mapping, HiSparse on AMD, Octave KV, checkpoint upgrade, and bugs fixed.
- [Standalone server](docs/STANDALONE.md), [kernel status](docs/STATUS.md), [optimisation notes](docs/OPTIMIZATION.md), [decode trace](docs/DECODE_TRACE.md).

## Upstream and Licensing

MIT-licensed (see [LICENSE](LICENSE)). Kernels build on [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (a ROCm port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3)). Plugin structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu); exact-row Octave and 4-bit KV attention kernels are adapted from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0). Model weights ([Qwen4-35B-A3B](https://huggingface.co/Qwen), quantized by [Mia-AiLab](https://huggingface.co/Mia-AiLab); optional [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) are downloaded separately under their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
