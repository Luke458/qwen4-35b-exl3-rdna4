# Qwen4-35B-A3B EXL3 on RDNA4 (vLLM main)

Local serving of **Qwen4-35B-A3B** as an EXL3 quant
([Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)) on an
**AMD Radeon RX 9070 XT (gfx1201, 16 GB)**, through vLLM main: an OpenAI-compatible endpoint with reasoning
and tool calls, **up to 160k tokens of context on a 16 GB card that also drives a desktop**, 70-85 tok/s decode.
Long context comes from vLLM's Octave KV cache (3-4 bits per value); vision runs at 32k and MTP speculative
decoding at 64k.
The same repo also serves **Qwen3.8-27B EXL3** with MTP and vision at ~80 tok/s ([below](#qwen38-27b)).

It is a vLLM plugin ([`vllm_plugin/`](vllm_plugin/README.md)) that runs the checkpoint's trellis-quantized
weights, including its 256-expert MoE layers, through custom gfx1201 kernels from a pinned ROCm port of
ExLlamaV3. vLLM main is built natively for gfx1201 by a script in this repo. No weights or compiled binaries
are distributed here.

| Qwen4-35B-A3B, 16 GB card | |
|---|---|
| context | 64k (default), 128k or 160k tokens, text; 64k with MTP; 32k with vision; Octave KV cache (`octave_k3v4`) |
| decode, one stream | 71-73 tok/s; **80-85 tok/s** with MTP; 79-80 tok/s with the fp8-KV profile (48k) |
| prompt processing | ~1.7k tok/s at 62-155k tokens, ~1.6k tok/s at 3.5k |
| server VRAM at peak | 14,431 MiB (64k) to 14,928 MiB (160k), with a near-full prompt: ~1-1.45 GiB left for the desktop |
| long-context recall | 5 of 5 hidden codes retrieved at 62k, 125k and 155k tokens |
| features | chat, reasoning (`reasoning` field), OpenAI tool calls; images in the `vision-32k` profile |

Measured on 2026-12-06/07 with vLLM commit `7f302bd`; the technical write-up, including the bugs found on the way,
is in [docs/QWEN4.md](docs/QWEN4.md). This is an experimental, narrowly tested setup: one card, one checkpoint.

## Quickstart (Qwen4-35B-A3B)

Prerequisites:
- Linux with the amdgpu driver and access to `/dev/kfd` and `/dev/dri`.
- A ROCm SDK at `/opt/rocm` with the HIP compiler, `rocm-cmake` and the `amdsmi` Python bindings. Tested with
  the CachyOS/Arch ROCm 10.2 packages; vLLM and torch come as ROCm 7.2 wheels plus a local build.
- Git, Python 3, [uv](https://docs.astral.sh/uv/).
- Disk: about 25 GB for the build (venv and vLLM source tree) plus 56 GB for the model. On btrfs, put the model
  in an **uncompressed** directory (step 2 below; [why](#limits)).
- RAM: the 38 GiB n-gram table is read from the checkpoint through the page cache rather than loaded; tested on a
  machine with 62 GB.

```bash
git clone https://github.com/Luke458/qwen4-35b-exl3-rdna4.git
cd qwen4-35b-exl3-rdna4

# 1. build vLLM main for gfx1201 into .venv-vllm, install the plugin, build the kernel extension
#    (~25 min plus downloads; re-running skips finished steps; --check shows what it would do)
vllm_plugin/tools/build_vllm_main.sh

# 2. download the tested checkpoint (56 GB). On btrfs, first create the directory with compression off:
#    mkdir -p ~/models/qwen4-35b-a3b-exl3-16gb && chattr +m ~/models/qwen4-35b-a3b-exl3-16gb
uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
  --revision 7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb

# 3. serve (64k context, text; ./serve-qwen4.sh --list shows the profiles)
./serve-qwen4.sh
```

The build clones vLLM at the pinned commit into `vendor/vllm-main`, creates `.venv-vllm` with torch
2.14.0+rocm7.2 and the tested package set, compiles vLLM for gfx1201 and builds the kernel extension into
`~/models/exl3ext-main`. `serve-qwen4.sh` checks VRAM headroom, then starts the server; set `MODEL_DIR`,
`EXL3_EXT_DIR` or `VENV` if things live elsewhere. Startup takes about 30 seconds when the checkpoint is in the
page cache.

When the log shows `Application startup complete`, the endpoint is **`http://127.0.0.1:8000/v1`** with model
ID **`qwen4-35b-a3b`** (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
python3 vllm_plugin/tools/bench_client.py --model qwen4-35b-a3b   # decode tok/s
```

Drop `chat_template_kwargs` and the model thinks first, returning its thoughts in the message's `reasoning`
field (allow a larger `max_tokens`). OpenAI-style `tools` come back as `tool_calls`. If your shell exports
`VLLM_API_KEY`, vLLM requires that key from clients. Stop the server with Ctrl-C.

## Profiles (Qwen4, 16 GB)

`./serve-qwen4.sh <profile>` picks one; arguments after the profile go to `vllm serve`. "Server peak" is the
server's own VRAM with a prompt close to the context limit. Everything else on the card (your desktop; check
`rocm-smi --showmeminfo vram` before starting) comes on top of it. The last column is 15,900 MiB minus the peak:
15,900 MiB of the card's 16,304 is the line the test runs' watchdog enforced, and the launcher warns when other
apps already use more than that allowance. The test desktop used 0.55-1.9 GiB depending on what was open.

| profile | context | KV cache | KV tokens | decode | prefill (long prompt) | server peak | desktop allowance |
|---|---:|---|---:|---|---|---:|---:|
| `64k` (default) | 65,536 | Octave, 480 MiB | 68,812 | 72 tok/s | 1,744 tok/s at 62k | 14,431 MiB | 1,469 MiB |
| `128k` | 131,072 | Octave, 900 MiB | 145,840 | 71-73 tok/s | 1,740 tok/s at 125k | 14,921 MiB | 979 MiB |
| `160k` | 163,840 | Octave, 1,150 MiB | 192,416 | 70-71 tok/s | 1,689 tok/s at 155k | 14,928 MiB | 972 MiB |
| `mtp1-64k` | 65,536 | Octave, 600 MiB | 69,905 | **80-85 tok/s** (MTP, 1 draft token) | 1,638 tok/s at 62k | 14,815 MiB | 1,085 MiB |
| `vision-32k` | 32,768 | Octave, 300 MiB | 35,498 | ~70 tok/s (server) | | 14,810 MiB | 1,090 MiB |
| `fp8-48k` | 49,152 | fp8, 672 MiB | 50,846 | 79-80 tok/s | 1,514 tok/s at 49k | 14,545 MiB | 1,355 MiB |

All profiles run one sequence with 1,024-token prefill chunks, no prefix caching, breakable CUDA graphs and a
32 MiB ROCr scratch limit; all but `mtp1-64k` capture graphs for batch size 1 only. `160k`, `mtp1-64k` and
`vision-32k` keep the hyper-connection down-projection as EXL3 (`EXL3_HC_EXL3=down`: ~300 MiB lower peak, ~3%
slower decode). MTP accepted the draft token 80% of the time at 64k (mean 1.80 tokens per step). The exact flags
are in `serve-qwen4.sh`; measurements and logs are in [docs/QWEN4.md](docs/QWEN4.md#16-gb-profiles).

**Octave vs fp8 KV.** Octave (`octave_k3v4`: K at 3 bits with a 4-bit RoPE block, V at 4 bits, from vLLM main's
ROCm backend) holds about 1.8x the tokens of fp8 in the same memory (90,624 vs 50,846 tokens in 672 MiB) and
prefilled ~15% faster at 45k tokens (1,740 vs 1,504 tok/s). With greedy sampling, a short answer (why the sky is
blue) matched fp8 word for word; a long summary was worded differently but stayed correct. Decode is about 8% slower than fp8 (73 vs 78-80 tok/s back to back). `fp8-48k` is the profile to pick for 8-bit KV.

## Limits

- **KV quality.** Upstream lists Octave's quality evaluation (GSM8K, long-document NLL) as still to be done. The
  checks here are a recall test (five four-digit codes hidden at 5-95% depth, all five retrieved at 62k, 125k and
  155k tokens) plus spot checks of chat, tool calls, summaries and one image. Use `fp8-48k` if you would rather
  not depend on a 3-4 bit cache.
- **Context vs. features.** Vision runs at 32k (`vision-32k`) and MTP at 64k (`mtp1-64k`); 128-160k is text only
  without MTP.
- **Vision checked on one test image.** Through the server, a drawn image with a red square, a blue circle and a
  green triangle was described correctly (all three shapes and colors, in every run).
- **Comparison with the checkpoint's model card.** Mia-AiLab's card targets 256K context with INT4 KV, vision and
  MTP on 16 GB using their TensorFold runtime, and does not publish a measured peak. With vLLM here, the measured
  limit on a 16 GB card shared with a desktop is 160k text-only with ~1 GiB left for the desktop, or 32k with
  vision, or 64k with MTP.
- **One request at a time**, no prefix caching: follow-up turns re-read the whole conversation.
- **Compressed storage slows the first requests.** The 38 GiB n-gram table is read in random 4 KiB rows from the
  checkpoint files. On btrfs with `compress=zstd` (the test machine's default), each row read decompresses a
  whole compressed extent, so the first requests after a start are slow. Cold server, first round, compressed vs
  uncompressed copy: a 3.5k-token prompt plus 200 tokens 9.46 s vs 6.65 s, the first tool call 4.67 s vs 0.90 s,
  the first 300-token decode 51.5 vs 66.9 tok/s (fp8 KV at 48k). Once warm both are the same (~5.1 s, ~78
  tok/s), and so is the load time. On btrfs, create the model directory with `chattr +m` (no compression for new files) before
  downloading into it, or copy an existing download into such a directory; `chattr` does not rewrite files
  already there.
- **Allocator.** Do not enable `expandable_segments` (`PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`): on this
  ROCm build it corrupted live weights. The launchers refuse it.
- Single GPU; the server binds to loopback. Exposing it remotely needs TLS, access controls or a hardened proxy.

## Qwen3.8-27B

Qwen3.8-27B EXL3 ([GestaltLabs/Qwen3.8-27B-EXL3-11.5GB](https://huggingface.co/GestaltLabs/Qwen3.8-27B-EXL3-11.5GB),
11.5 GB) runs through the same plugin and the same native vLLM main build, with MTP-3 speculative decoding,
vision, reasoning and tool calls. It was first released on vLLM 0.28 in a container
([Luke458/qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4)); on vLLM main it was
regression-tested on 2026-12-06/07 and runs at parity or better:

| | vLLM 0.28 (container, 2026-09-26) | vLLM main (native, 2026-12-07) |
|---|---|---|
| model load (with MTP, vision) | 10.86 GiB | 10.86 GiB |
| **32k, int8 KV, vision**: KV tokens | 35,108 | 33,332 (832-token pages on main) |
| decode prose / code / story | 80 / 99 / 65 tok/s | **80.7 / 102.3 / 68.2** tok/s |
| long prompt | 27k tokens at 1.3k tok/s | 25,119 tokens at 1,314 tok/s |
| server peak | 14,755 MiB (near-max prompt, 1 MP image, 4 streams) | 14,718 MiB (25k prompt, 1 MP image; 4 streams not run) |
| **48k, 4-bit KV**: pool | 1.46 GB, 53,426 tokens | 1.58 GB, 53,248 tokens (1.46 GB refuses to start on main) |
| decode prose / code / story | ~80 tok/s; 72 at 41k | 80.7 / 100.3 / 63.1 tok/s |
| long prompt | 41k tokens at 0.96k tok/s (before the prefill tiling) | 36,871 tokens at 1,319 tok/s |
| server peak | ~14,800 MiB with vision | 14,540 MiB text-only at 37k |
| **64k, 4-bit KV**: pool | 1.76 GB, 70,217 tokens | 1.87 GB, 70,055 tokens |
| decode prose / code / story | ~80 tok/s; 63-68 at 53-62k | 80.5 / 100.0 / 62.8 tok/s |
| long prompt | 51k tokens at 1.16k tok/s | 25k tokens at 1,402 tok/s (51-61k not run) |
| server peak | 14.5-14.8 GiB text-only at 53-62k | 14,367 MiB text-only at 25k |
| **no MTP, int8 KV**: decode | 42 tok/s | 43.6 tok/s (38.4 at 25k), offline |

On main, MTP's mean acceptance length was 2.4-3.0 tokens per step. vLLM main turns on breakable CUDA graphs for
this model family on ROCm by itself, and the 0.28 stall with a full KV pool (a prompt near max-model-len with no
spare pages) does not happen on main. The plugin's prefill attention tiling gains only ~3% there, because main's
own tile for head size 256 is already larger. The **Radeon AI PRO R9700 (32 GB)** is the same Navi 48 / gfx1201
chip, so the same build runs there, with room for up to the model's full 262k context
(see [32 GB cards](#32-gb-cards-radeon-ai-pro-r9700)).

### Quickstart (Qwen3.8)

Same prerequisites and build as [for Qwen4](#quickstart-qwen4-35b-a3b); the model needs 12 GB of disk.

```bash
vllm_plugin/tools/build_vllm_main.sh        # skip if already built for Qwen4

uvx --from huggingface_hub hf download GestaltLabs/Qwen3.8-27B-EXL3-11.5GB \
  --revision 0e6c4a863b945dbaf9657343fedd876c45e64dd5 --local-dir ~/models/qwen3.8-27b-exl3-11.5gb

./serve.sh            # 32k context, MTP-3, vision; ./serve.sh --list shows the profiles
```

`serve.sh` checks VRAM headroom, then starts the server through `vllm_plugin/run_exl3_native.sh`. Set `MODEL_DIR`,
`EXL3_EXT_DIR` or `VENV` if things live elsewhere. When the log shows `Application startup complete`, the
endpoint is **`http://127.0.0.1:8000/v1`** with model ID **`qwen38-27b-exl3`** (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b-exl3","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
python3 vllm_plugin/tools/bench_client.py --model qwen38-27b-exl3   # decode tok/s
```

Thinking is on by default: drop `chat_template_kwargs` and the model thinks first, returning its thoughts
in the message's `reasoning` field (allow a larger `max_tokens`). OpenAI-style `tools` come back as
`tool_calls`, and images are accepted as `image_url` content parts (capped at 1 MP) when the vision tower is
loaded. Stop the server with Ctrl-C.

### Profiles (Qwen3.8, 16 GB)

`./serve.sh <profile>` picks one; all use MTP-3 and up to 4 concurrent sequences. "Server peak" is the server's
own VRAM on vLLM main. Your desktop's VRAM use (`rocm-smi --showmeminfo vram` before starting) comes on top of
it, out of the card's 16,304 MiB; the last column is how much desktop VRAM fits.

| profile | context | KV cache | vision | decode (prose / code / story) | server peak | desktop VRAM that fits |
|---|---:|---|---|---|---:|---:|
| `32k` (default) | 32,768 | int8 | on | 80.7 / 102.3 / 68.2 tok/s | 14,718 MiB | ~1.2 GiB |
| `48k-int4` | 49,152 | 4-bit | off | 80.7 / 100.3 / 63.1 tok/s | 14,540 MiB | ~1.5 GiB |
| `64k-int4` | 65,536 | 4-bit | off | 80.5 / 100.0 / 62.8 tok/s | 14,367 MiB at 25k; ~14,800 (est.) full | ~1.3 GiB |

- **int8 KV cache:** its teacher-forced logits match an fp16 cache.
- **4-bit KV cache:** holds twice as many tokens per byte. It keeps each sequence's first 4 tokens and newest
  128 tokens exact, and decodes close to fp16 but measurably different: KL 0.0009–0.0012 on long text (int8:
  0.00007), top-1 agreement 99.1–99.2% (measured on 0.28; same kernels on main).
- **Vision:** the int4 profiles were measured text-only and start that way; `EXL3_TEXT_ONLY=0` loads the vision
  tower (not measured on main; on 0.28 it added ~0.45 GiB). `EXL3_TEXT_ONLY=1 ./serve.sh` skips it for 32k.
- **64k-int4 peak:** prompts of 51-61k tokens were not run on main, so the headroom check uses ~14,800 MiB,
  the 0.28 text-only figure at that length.
- **Dropped profiles:** 0.28's `40k` (int8) and `64k` (int8, no MTP, 8 streams) have not been measured on main;
  the int4 profiles cover long context with MTP. Use the 0.28 release for them, or pass the flags manually.
- **Extra arguments** after the profile go to `vllm serve`, e.g. `./serve.sh 32k --generation-config vllm`.
- **Manual launch:** the [plugin README](vllm_plugin/README.md) lists the flags, memory notes and the tools.

**Legacy vLLM 0.28 route.** `vllm_plugin/run_exl3_server.sh`, `vllm_plugin/tools/build_ext_in_image.sh` and
`vllm_plugin/patches/vllm-0.28.0-rdna4/` still run the plugin in the `capicua25x/vllm-rocm-rdna4:0.28.0-rdna4`
image with podman (ROCm in the container, no host ROCm needed). They are kept for reference and no longer
maintained; the release that used them is [Luke458/qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4).

### 32 GB cards (Radeon AI PRO R9700)

The R9700 uses the same Navi 48 chip as the RX 9070 XT: gfx1201, 64 compute units and a 256-bit GDDR6 bus. So the
build and the plugin are the same, and decode speed, which is limited by memory bandwidth,
should match (~80 tok/s with MTP, ~42 without). The extra 16 GB goes to KV cache:

| `./serve.sh` profile | context | KV pool | estimated server peak |
|---|---:|---:|---:|
| `128k` | 131,072 | 5.25 GB | ~18,700 MiB |
| `256k` | 262,144 (the model's maximum) | 9.9 GB | ~23,800 MiB |

These are **untested**: no 32 GB card was available, and they have not been run on vLLM main either.

- **Sizing:** the KV pools use vLLM 0.28's page math (28,853,760-byte pages, with at least 3 spare so a
  full-length prompt cannot stall). Pages on main hold slightly fewer tokens (the 32k pool holds 33,332 tokens
  instead of 35,108), so if vLLM reports that the pool is too small for the context, raise
  `--kv-cache-memory-bytes` (extra arguments after the profile override the profile's own). The peaks are the measured non-KV footprint plus
  the pool plus the prefill-time fp16 copy of the context's KV. The script refuses these profiles on cards
  with less than ~30 GB.
- **4-bit KV cache:** `--kv-cache-dtype int4_per_token_head` would roughly halve these pools (262k in
  ~5.3 GB), also untested.
- **Speed at long context:** very long prompts are slow to read the first time, roughly 4 minutes for 128k
  tokens and 15 minutes for 262k on current measurements (prefix caching makes follow-up turns fast).
  Decode also slows as the context fills (~60–70 tok/s at 40–60k).
- **Limits:** the plugin is single-GPU, so two cards cannot be pooled with tensor parallelism. On a 32 GB card
  you can raise `--max-num-seqs` for more concurrent long requests.

#### Higher-bitrate quants on 32 GB

A 32 GB card can also hold less-quantized versions of the model. turboderp's official
[Qwen3.8-27B-exl3](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) has `4.00bpw`, `5.00bpw` and `6.00bpw` branches.
They use the same `mul1` codebook as the tested checkpoint (which averages ~2.9 bpw in its decoder layers) and
include the MTP head. They are **untested** here; the estimates below scale the measured speed by weight size:

| branch | download | context that fits (est.) | decode without / with MTP (est.) |
|---|---:|---|---:|
| `4.00bpw` | 15.7 GiB | full 262k | ~31 / ~58 tok/s |
| `5.00bpw` | 18.5 GiB | ~128k (262k marginal) | ~25 / ~48 tok/s |
| `6.00bpw` | 21.4 GiB | ~128k | ~21 / ~40 tok/s |

4.0 bpw is likely the best balance: a clear quality step up from ~3 bpw, still fast, and full context. These
quants keep the input embedding in bf16 (2.4 GiB on the GPU, vs 1.2 GiB for the tested checkpoint's fp8 table)
and the vision tower unquantized; the plugin handles both. The `serve.sh` profiles are sized for the tested
checkpoint, so for these run `MODEL_DIR=... ./serve.sh 128k` and adjust `--kv-cache-memory-bytes` if needed
(the plugin warns at startup when the pool is too small for the context). None of them fit on a 16 GB card.

## Other routes and research

- [Qwen4 technical notes](docs/QWEN4.md): architecture mapping, the plugin pieces, findings (an exllamav3
  reduction bug that skewed MoE outputs on AMD, allocator weight corruption, building vLLM main on a ROCm 10.2
  host), memory and open issues.
- [Standalone server](docs/STANDALONE.md): the original single-user server on the ROCm fork's runtime without
  vLLM (~29 tok/s for Qwen3.8; Qwen4 decodes at 25-28 tok/s in the fork's runtime), kept for reference and for
  kernel experiments.
- [Kernel status](docs/STATUS.md), [optimisation notes](docs/OPTIMIZATION.md), [decode trace](docs/DECODE_TRACE.md)
  and the [vLLM port assessment](docs/VLLM_PORT_ASSESSMENT.md): the research that led to the plugin.

## Scope and safety

- Linux and one gfx1201 GPU: RX 9070 XT (tested) or Radeon AI PRO R9700 (same chip, untested).
- vLLM main at `7f302bd` built natively (torch 2.14.0+rocm7.2, host ROCm 10.2) for both models. The legacy
  Qwen3.8 route uses the `capicua25x/vllm-rocm-rdna4:0.28.0-rdna4` image (vLLM 0.28, ROCm 7.2.3).
- The servers bind to loopback. Exposing them remotely needs TLS, access controls or a hardened proxy.
- Do not enable PyTorch's `expandable_segments`: it caused a GPU fault on vLLM 0.28 and corrupted weights with
  the fork's runtime.

## Upstream and licensing

MIT-licensed (see [LICENSE](LICENSE)). The kernels build on
[CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) at a pinned revision,
itself a port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3). The vLLM plugin's
structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu). Qwen4 runs on
[vLLM](https://github.com/vllm-project/vllm) main, whose Qwen4 support came with
[vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659); the legacy Qwen3.8 route runs on
[vllm-rocm-rdna4](https://github.com/Capicua25x/vllm-rocm-rdna4), and the plugin's 4-bit KV attention kernel is
adapted from vLLM's (Apache-2.0). The models are [Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B and
Qwen3.8-27B, quantized by [Mia-AiLab](https://huggingface.co/Mia-AiLab) and GestaltLabs. See
[third-party notices](THIRD_PARTY_NOTICES.md). Model weights are downloaded separately and remain subject to
their own license.
