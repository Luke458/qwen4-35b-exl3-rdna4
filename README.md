# Qwen4-35B-A3B EXL3 on RDNA4 (vLLM main)

Local serving of **Qwen4-35B-A3B** as an EXL3 quant
([Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)) on an
**AMD Radeon RX 9070 XT (gfx1201, 16 GB)**, through vLLM main: an OpenAI-compatible endpoint with reasoning,
tool calls and images, and **the model's full 256k-token context on a 16 GB card that also drives a desktop**.

- **Long context:** vLLM's Octave KV cache (3-4 bits per value), with the attention layers' K/V kept in 2 GiB of
  pinned host RAM (vLLM's HiSparse, wired for AMD by this repo). Recall of five hidden codes is 5/5 at 250k tokens.
- **Fast follow-up turns:** prefix caching. After a 250k-token conversation, the next turn starts in ~1.4 s.
- **Decode:** 106-116 tok/s for one stream after fusing the decode path's kernels and tuning the GEMVs for
  RDNA4's issue rate (fork patches 0005, 0007, 0009, 0010); 127-133 tok/s with MTP speculative decoding, whose
  verify step runs every weight matrix once for all its tokens (fork patch 0006). Two parallel requests: 151 tok/s
  combined.
- **Checkpoint:** Mia-AiLab's upgraded quant of 2026-12-06 (KL to BF16 -20% by its card; our held-out perplexity
  -1.1%) with Qwen's updated MTP head of 2026-12-07 spliced in ([details](docs/QWEN4.md#checkpoint-upgrade-2026-12-08)).
- **Vision:** images up to 1 MP at the full 256k context, with the vision tower on the GPU and its weights
  streamed from host RAM (~1 s per new image, ~10 MiB of VRAM between images).
- **Two requests at once** in the `2x64k-host` profile.

It is a vLLM plugin ([`vllm_plugin/`](vllm_plugin/README.md)) that runs the checkpoint's trellis-quantized
weights, including its 256-expert MoE layers, through custom gfx1201 kernels from a pinned ROCm port of
ExLlamaV3. vLLM main is built natively for gfx1201 by a script in this repo. No weights or compiled binaries
are distributed here.

| Qwen4-35B-A3B, 16 GB card | |
|---|---|
| context | up to 262,144 tokens (the model's maximum) |
| decode, one stream | **106-116 tok/s**, **127-133 tok/s** with MTP; 62-63 tok/s with a 250k-token context (before the decode fusions) |
| prompt processing | 1.4-1.7k tok/s (a 250k-token prompt takes ~2.6-2.9 minutes); cached prefixes are skipped |
| server VRAM at peak | 14,431-15,125 MiB depending on the profile, leaving 775-1,469 MiB for the desktop |
| features | chat, reasoning (`reasoning` field), OpenAI tool calls, images (`vision-*` profiles) |
| host | Linux, ROCm SDK; the default profile pins 2 GiB of RAM (tested with 62 GB) |

Measured on 2026-12-06/08 with vLLM commit `7f302bd`. The technical write-up, including the bugs found on the
way, is in [docs/QWEN4.md](docs/QWEN4.md). This is an experimental, narrowly tested setup: one card, one
checkpoint, one request at a time.

## Quickstart

Prerequisites:
- Linux with the amdgpu driver and access to `/dev/kfd` and `/dev/dri`.
- A ROCm SDK at `/opt/rocm` with the HIP compiler, `rocm-cmake` and the `amdsmi` Python bindings. Tested with
  the CachyOS/Arch ROCm 10.2 packages; vLLM and torch come as ROCm 7.2 wheels plus a local build.
- Git, Python 3, [uv](https://docs.astral.sh/uv/).
- Disk: about 25 GB for the build (venv and vLLM source tree) plus 56 GB for the model. On btrfs, put the model
  in an **uncompressed** directory (step 2 below; [why](#limits)).
- RAM: the 38 GiB n-gram table is read from the checkpoint through the page cache rather than loaded, and the
  default profile pins 2 GiB for the K/V cache; tested on a machine with 62 GB.

```bash
git clone https://github.com/Luke458/qwen4-35b-exl3-rdna4.git
cd qwen4-35b-exl3-rdna4

# 1. build vLLM main for gfx1201 into .venv-vllm, install the plugin, build the kernel extension
#    (~25 min plus downloads; re-running skips finished steps; --check shows what it would do)
vllm_plugin/tools/build_vllm_main.sh

# 2. download the tested checkpoint (56 GB) and Qwen's updated MTP head (0.35 GB), then splice the head in.
#    On btrfs, first create the download directory with compression off:
#    mkdir -p ~/models/qwen4-35b-a3b-exl3-16gb-mia && chattr +m ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
  --revision 550992c508ef102309bb4e80b0c2bc3053c1a780 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download turboderp/Qwen4-35B-A3B-exl3 mtp3.safetensors \
  --revision 09730264559e1fefd927d2b69dc8470a619619c7 --local-dir ~/models/qwen4-mtp-head
python3 vllm_plugin/tools/splice_mtp_head.py ~/models/qwen4-35b-a3b-exl3-16gb-mia \
  ~/models/qwen4-mtp-head/mtp3.safetensors ~/models/qwen4-35b-a3b-exl3-16gb
#    then delete the two download directories (on btrfs the splice shares their data, so this costs no space)

# 3. serve (default: 256k context, text, K/V in host RAM, prefix caching; --list shows the other profiles)
./serve-qwen4.sh
```

The build clones vLLM at the pinned commit into `vendor/vllm-main`, creates `.venv-vllm` with torch
2.14.0+rocm7.2 and the tested package set, compiles vLLM for gfx1201 and builds the kernel extension into
`~/models/exl3ext-main`. `serve-qwen4.sh` checks VRAM and RAM headroom, then starts the server; set `MODEL_DIR`,
`EXL3_EXT_DIR` or `VENV` if things live elsewhere. Startup takes about 30 seconds when the checkpoint is in the
page cache; the first start also compiles a small attention kernel (~15 s, cached in `~/.cache/exl3rocm`).
After pulling new kernel patches (`vllm_plugin/patches/exl3-fork`), re-run `build_vllm_main.sh`: it rebuilds the
extension when its patch set differs from the checkout's.

When the log shows `Application startup complete`, the endpoint is **`http://127.0.0.1:8000/v1`** with model
ID **`qwen4-35b-a3b`** (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
python3 vllm_plugin/tools/bench_client.py --model qwen4-35b-a3b   # decode tok/s
```

Drop `chat_template_kwargs` and the model thinks first, returning its thoughts in the message's `reasoning`
field (allow a larger `max_tokens`). OpenAI-style `tools` come back as `tool_calls`; in the `vision-*` profiles,
images are accepted as `image_url` content parts (capped at 1 MP). If your shell exports `VLLM_API_KEY`, vLLM
requires that key from clients. Stop the server with Ctrl-C.

## Profiles

`./serve-qwen4.sh <profile>` picks one; arguments after the profile go to `vllm serve`. "Server peak" is the
server's own VRAM with a prompt close to the context limit. Everything else on the card (your desktop; check
`rocm-smi --showmeminfo vram` before starting) comes on top of it. The last column is 15,900 MiB minus the peak:
15,900 MiB of the card's 16,304 is the line the test runs' watchdog enforced, and the launcher warns when other
apps already use more than that allowance. The test desktop used 0.55-1.9 GiB depending on what was open.

**Which one:**
- `256k-host` (default) for chat and long documents: full context, fast follow-up turns, the most desktop
  headroom of the long-context profiles.
- `mtp1-128k-host`: MTP speculative decoding, the fastest long-context profile (127 vs 106 tok/s for
  `256k-host`) with half the context.
- `vision-256k-host` for images.
- `2x64k-host` when a client sends requests in parallel (for example a chat UI's background title request).
- `64k` for the most conservative setup: everything on the GPU, no pinned host RAM, no HiSparse (experimental in
  vLLM), the most desktop headroom; but no prefix caching, so each turn re-reads the conversation.
- `fp8-48k` for an 8-bit KV cache.

K/V in host RAM, prefix caching:

| profile | context | KV cache | decode | prefill (long prompt) | server peak | desktop allowance |
|---|---:|---|---|---|---:|---:|
| `256k-host` (default) | 262,144 | Octave, 540 MiB GPU + 2 GiB host | **105.7 tok/s**; 62-63 at 250k (before the fusions) | 1,420-1,580 tok/s at 250k; follow-ups 1.4 s | 14,590 MiB | 1,310 MiB |
| `vision-256k-host` (GPU vision tower, streamed weights) | 262,144 | Octave, 540 MiB GPU + 2 GiB host | 62-67 tok/s | 1,436 tok/s at 250k; 1 MP image ~1 s | 14,711 MiB | 1,189 MiB |
| `mtp1-128k-host` (MTP) | 131,072 | Octave, 440 MiB GPU + 2 GiB host | **126.9 tok/s**; 80 at 125k (before patch 0006) | 1,544-1,566 tok/s at 125k | 15,054 MiB | 846 MiB |
| `2x64k-host` (two requests at once) | 65,536 each | Octave, 500 MiB GPU + 2 GiB host | **151 tok/s combined** for two 300-token requests (139 before patch 0007, 80 before the fusions) | ~1,500 tok/s at 60k | 14,960 MiB | 940 MiB |

KV cache on the GPU, no prefix caching:

| profile | context | KV cache | decode | prefill (long prompt) | server peak | desktop allowance |
|---|---:|---|---|---|---:|---:|
| `64k` | 65,536 | Octave, 480 MiB | **116 tok/s** | 1,744 tok/s at 62k | 14,431 MiB | 1,469 MiB |
| `128k` | 131,072 | Octave, 900 MiB | 71-73 tok/s | 1,740 tok/s at 125k | 14,921 MiB | 979 MiB |
| `160k` | 163,840 | Octave, 1,150 MiB | 70-71 tok/s | 1,689 tok/s at 155k | 14,928 MiB | 972 MiB |
| `mtp1-64k` (MTP) | 65,536 | Octave, 600 MiB | **133 tok/s** | 1,638 tok/s at 62k | 14,815 MiB | 1,085 MiB |
| `vision-32k` (GPU vision tower) | 32,768 | Octave, 300 MiB | ~70 tok/s | | 14,810 MiB | 1,090 MiB |
| `vision-64k` (CPU vision tower) | 65,536 | Octave, 480 MiB | 71-72 tok/s | 1,722 tok/s at 62k | 14,540 MiB | 1,360 MiB |
| `vision-128k` (CPU vision tower) | 131,072 | Octave, 900 MiB | | | 14,990 MiB | 910 MiB |
| `fp8-48k` | 49,152 | fp8, 672 MiB | 79-80 tok/s | 1,514 tok/s at 49k | 14,545 MiB | 1,355 MiB |

Decode figures in bold were measured with the decode fusions and fork patches 0005-0007, 0009 and 0010 (2026-12-08,
`bench_client.py` median); the others predate them, which together made decode 53-61% faster without MTP, 46-66%
with it and 88% with two requests ([fusions](docs/QWEN4.md#decode-fusions),
[patch 0006](docs/QWEN4.md#multi-row-verify-fork-patch-0006),
[patches 0007-0010](docs/QWEN4.md#decode-issue-rate-and-fewer-launches-fork-patches-0007-0009-0010)). Prefill and
peak figures predate them too; the fusions lowered the smoke-test peaks by 85-220 MiB.

All profiles run one sequence with 1,024-token prefill chunks, breakable CUDA graphs and a 32 MiB ROCr scratch
limit. The exact flags are in `serve-qwen4.sh`; measurements and logs are in
[docs/QWEN4.md](docs/QWEN4.md#16-gb-profiles).

- **K/V in host RAM (`*-host`).** The 10 attention layers' main K/V lives in pinned host memory through vLLM's
  HiSparse connector. The GPU holds the attention indexer's keys, a small page cache and the rows each decode step
  selects, so the GPU KV pool stays at 440-540 MiB whatever the context. KV quality is the same as with the cache
  on the GPU (mean KL vs an fp16 cache 0.0159 for both). The server pins 2 GiB more host RAM.
- **Prefix caching.** A follow-up turn re-reads only what is new, in 2,112-token blocks: after a 60k-token
  conversation the next turn started in 0.7 s instead of 40 s, after 250k in 1.4 s instead of ~2.9 minutes. KV
  quality after a cache hit is unchanged (KL 0.0136 vs 0.0137); prefill is ~4% slower.
- **MTP** (one draft token) accepts the draft 76-80% of the time, for 1.7-1.8 tokens per step at ~1.4x the cost
  of a plain step. With MTP at 256k (no prefix caching) decode
  stays at 78 tok/s with a 250k-token context, at a 15,125 MiB peak; no profile uses it (see the
  [notes](docs/QWEN4.md#256k-kv-in-host-ram-hisparse)).
- **Vision tower.** `vision-256k-host` keeps the tower's 0.83 GiB of weights in pinned host RAM and copies each
  block to the GPU just before it runs (`EXL3_VISION_STREAM=1`): a request with a new 1 MP image takes ~1-1.7 s.
  `vision-32k` keeps the weights on the GPU (0.84 GiB); `vision-64k` and `vision-128k` run the tower on the CPU
  (`EXL3_VISION_CPU=1`: ~15 s per new 1 MP image on a 6-core Ryzen 5 5600X, ~2 GiB more RAM).
- **`EXL3_HC_EXL3=down`** (the `*-host`, `160k`, `mtp1-64k` and `vision-32k` profiles) keeps the hyper-connection
  down-projection as EXL3: ~300 MiB lower peak, ~3% slower decode.
- **Octave vs fp8 KV.** Octave (`octave_k3v4`: K at 3 bits with a 4-bit RoPE block, V at 4 bits, from vLLM
  main's ROCm backend) holds about 1.8x the tokens of fp8 in the same memory and prefills ~15% faster, but decodes
  ~8% slower (73 vs 78-80 tok/s) and is measurably further from fp16 (below).

## Limits

- **KV quality.** Measured as KL divergence from an fp16 KV cache, over 17k teacher-forced decode positions
  (36 prompts up to 28k tokens). `octave_k3v4` scores 0.016 mean KL, about 1.6x fp8's 0.010. Its top choice
  matches fp16's at 97.0% of positions, vs 97.6% for fp8. No task benchmark yet. Use `fp8-48k` if you would
  rather not depend on a 3-4 bit cache. Details in [docs/QWEN4.md](docs/QWEN4.md#octave-kv-cache).
- **One request at a time** except in `2x64k-host`; elsewhere a second request waits in the queue.
- **Prefix caching only in the host profiles.** The profiles with the KV cache on the GPU re-read the whole
  conversation each turn.
- **HiSparse is experimental** in vLLM main. This plugin wires it for the AMD attention path
  (`exl3rocm/hisparse_qsa.py`, `exl3rocm/octave_exact.py`); it was tested with one request at a time on one card.
- **Desktop headroom.** The profiles leave 775-1,469 MiB of VRAM for everything else on the card. A browser, a
  game or another GPU job can use more; the launcher warns at start, but VRAM other apps take later can still
  exhaust the card.
- **Vision checked on one test image.** A drawn image with a red square, a blue circle and a green triangle was
  described correctly through the server (all three shapes and colors, in every run).
- **Comparison with the checkpoint's model card.** Mia-AiLab's card targets 256K context with INT4 KV, vision and
  MTP on 16 GB using their TensorFold runtime and does not publish a measured peak. Here, 256k runs with vision;
  MTP runs at 128k with prefix caching (256k with MTP fits only without it, with ~0.75 GiB left for the desktop).
- **Compressed storage slows the first requests.** The 38 GiB n-gram table is read in random 4 KiB rows from the
  checkpoint files. On btrfs with `compress=zstd`, each row read decompresses a whole compressed extent: on a
  cold server a 3.5k-token prompt plus 200 tokens took 9.46 s instead of 6.65 s and the first tool call 4.67 s
  instead of 0.90 s. Once warm both are the same. On btrfs, create the model directory with `chattr +m` before
  downloading into it, or copy an existing download into such a directory; `chattr` does not rewrite files
  already there.
- **Allocator.** Do not enable `expandable_segments` (`PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`): on this
  ROCm build it corrupted live weights. The launcher refuses it.
- **32 GB cards.** The Radeon AI PRO R9700 has the same gfx1201 chip, so the build should run there unchanged,
  with room to keep the whole cache on the GPU. Untested; the profiles are sized for 16 GB.
- Single GPU; the server binds to loopback. Exposing it remotely needs TLS, access controls or a hardened proxy.

## Other routes and research

- [Qwen4 technical notes](docs/QWEN4.md): architecture mapping, the plugin pieces, findings (an exllamav3
  reduction bug that skewed MoE outputs on AMD, allocator weight corruption, building vLLM main on a ROCm 10.2
  host, HiSparse on AMD), memory and open issues.
- [Standalone server](docs/STANDALONE.md): the original single-user server on the ROCm fork's runtime without
  vLLM (Qwen4 decodes at 25-28 tok/s there), kept for reference and for kernel experiments.
- [Kernel status](docs/STATUS.md), [optimisation notes](docs/OPTIMIZATION.md), [decode trace](docs/DECODE_TRACE.md)
  and the [vLLM port assessment](docs/VLLM_PORT_ASSESSMENT.md): the research that led to the plugin.

## Upstream and licensing

MIT-licensed (see [LICENSE](LICENSE)). The kernels build on
[CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) at a pinned revision,
itself a port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3). The vLLM plugin's
structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu); its exact-row attention kernel
is a build-time patch of vLLM's Octave kernel and its 4-bit KV attention kernel is adapted from vLLM's (both
Apache-2.0). Qwen4 runs on [vLLM](https://github.com/vllm-project/vllm)
main, whose Qwen4 support came with [vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659). The model is
[Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B, quantized by [Mia-AiLab](https://huggingface.co/Mia-AiLab).
See [third-party notices](THIRD_PARTY_NOTICES.md). Model weights are downloaded separately and remain subject to
their own license.
