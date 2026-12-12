# Qwen4-35B-A3B EXL3 on RDNA4 (vLLM main)

Serve **Qwen4-35B-A3B** on one **AMD Radeon RX 9070 XT (gfx1201, 16 GB)** that also drives a desktop: an
OpenAI-compatible vLLM server with reasoning, tool calls, 1 MP images and **256k-token context**, decoding at
**173 tok/s** through the server with MTP-3 speculative decoding (219 tok/s offline, up to 335 tok/s on math with
DFlash2).

The repository holds a vLLM plugin ([`vllm_plugin/`](vllm_plugin/README.md)) with custom gfx1201 kernels on a ROCm
port of ExLlamaV3, and a script that builds vLLM main for gfx1201. It ships no weights or binaries.

## Benchmarks

RX 9070 XT 16 GB, measured 2026-12-12: kernel patches `0001`–`0014`, vLLM `7f302bd`, stock checkpoint, Octave KV
cache (`octave_k3v4`). All four profiles serve the full 262,144-token context with attention K/V in pinned host
RAM and prefix caching.

| Profile | Decoding | Images | Decode | Code | 137k prompt | Follow-up | VRAM peak | Desktop headroom |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| **`vision-mtp3-256k-host`** (default) | MTP-3 | yes | **173.2** | 215.3 | 45.3 s | 1.3 s | 14,265 MiB | 1,365 MiB |
| `vision-dflash2-256k-host` | DFlash2 `N=5` | yes | 151.9 | 238.3 | 43.2 s | 2.7 s | 14,430 MiB | 1,365 MiB |
| `vision-256k-host` | plain | yes | 121.6 | 120.8 | 45.4 s | 2.0 s | 13,773 MiB | 1,350 MiB |
| `256k-host` | plain | no | 127.3 | 126.9 | 43.0 s | 2.0 s | 13,755 MiB | 1,470 MiB |

Measured through the HTTP server. Decode is tok/s, the median of 6 greedy 256-token requests (3 prompts × 2);
code is the coding prompt's mean. 137k prompt is the time to read a 137k-token prompt and answer it (all 5 hidden
codes recalled in every profile); follow-up is the next turn's answer time with the prompt prefix-cached. VRAM peak
is the server's measured peak (fdinfo); desktop headroom is what the launcher leaves other apps: 15,900 MiB minus
its VRAM budget for the profile, which sits above the measured peak.

Offline, without the HTTP server (8k context, 6 greedy prompts × 512 tokens, better of two rounds): plain decode
137.0 tok/s, MTP-3 218.9 tok/s (266 on code, 274 on math), DFlash2 `N=5` 195.8 tok/s (297 on code, 335 on math).

Per-kernel measurements and history are in [docs/QWEN4.md](docs/QWEN4.md) and
[docs/BANDWIDTH_OPTIMIZATION_PLAN.md](docs/BANDWIDTH_OPTIMIZATION_PLAN.md).

## Quickstart

You need Linux with the `amdgpu` driver (access to `/dev/kfd` and `/dev/dri`), a ROCm SDK at `/opt/rocm` with
`hipcc`, `rocm-cmake` and the `amdsmi` Python bindings, Git, Python 3 and [uv](https://docs.astral.sh/uv/);
~25 GB of disk for the build plus 56 GB for the checkpoint; and enough RAM for 2 GiB of pinned host KV plus a
page-cached 38 GiB n-gram table (tested with 62 GB).

```bash
git clone https://github.com/Luke458/qwen4-35b-exl3-rdna4.git
cd qwen4-35b-exl3-rdna4

# 1. Build vLLM main for gfx1201, the plugin and the kernel extension (~25 min; re-run after pulling)
vllm_plugin/tools/build_vllm_main.sh

# 2. Download the checkpoint and splice in Qwen's updated MTP head (on btrfs, chattr +m the folder first)
uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
  --revision 550992c508ef102309bb4e80b0c2bc3053c1a780 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download turboderp/Qwen4-35B-A3B-exl3 mtp3.safetensors \
  --revision 09730264559e1fefd927d2b69dc8470a619619c7 --local-dir ~/models/qwen4-mtp-head
python3 vllm_plugin/tools/splice_mtp_head.py ~/models/qwen4-35b-a3b-exl3-16gb-mia \
  ~/models/qwen4-mtp-head/mtp3.safetensors ~/models/qwen4-35b-a3b-exl3-16gb

# 3. Serve (default profile: vision-mtp3-256k-host)
./serve-qwen4.sh
```

When the log prints `Application startup complete`, the API is at `http://127.0.0.1:8000/v1` with model
`qwen4-35b-a3b` (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Leave out `chat_template_kwargs` to let the model think (returned in the message's `reasoning` field). OpenAI
`tools` come back as `tool_calls`, and `vision-*` profiles accept `image_url` parts up to 1 MP. Export
`VLLM_API_KEY` to require a bearer token. Logs go to `~/.cache/vllm-main-exl3/serve.log`.

Optional downloads:
- **Unbound checkpoint** (abliterated, 2.92 bpw, updated MTP head included):
  [`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB).
  Serve it with `MODEL_DIR=<folder> ./serve-qwen4.sh`, or set `MODEL_DIR` in `.env.local`. It uses ~470 MiB more
  VRAM.
- **DFlash2 drafter** for the `*dflash2*` profiles (0.8 GB): `uvx --from huggingface_hub hf download
  RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4-35b-a3b-dflash2`.

## Profiles

Run `./serve-qwen4.sh <profile>`; extra flags go to `vllm serve`. The 256k profiles above are the recommended
ones. `./serve-qwen4.sh --list` prints the rest with their VRAM budgets: GPU-only profiles with shorter contexts
(16k–160k, no host RAM), MTP-1/2/4 and DFlash2 `N=7` variants, two concurrent requests (`2x64k-host`) and an
8-bit KV cache (`fp8-48k`); [`vllm_plugin/README.md`](vllm_plugin/README.md) describes them.

## How it works

- **EXL3 kernels for RDNA4** ([`vllm_plugin/patches/exl3-fork/`](vllm_plugin/patches/exl3-fork), patches
  `0001`–`0014` on a pinned ROCm port of ExLlamaV3): trellis decode tuned to RDNA4's issue rate, multi-row GEMV for
  speculative verify windows, and fused MoE kernels for single tokens, verify windows of up to 16 tokens, and
  whole prefill chunks (WMMA, exact fixed-point combine).
- **Triton fusions** ([`vllm_plugin/exl3rocm/`](vllm_plugin/exl3rocm)): single-launch GDN decode, INT8 W8A16
  kernels for the hyper-connections and the DFlash2 drafter, deferred MoE combine, and an RDNA4 top-k/top-p
  sampler.
- **256k context on 16 GB:** vLLM's Octave KV cache (3–4 bits per value) and HiSparse with attention K/V in host
  RAM, ported to AMD. An L2-scratch residency kernel replaces HiSparse's LDS tables, whose 64 KiB limit on RDNA4
  otherwise rules out MTP-3 and DFlash2 with host KV.
- **VRAM:** a vision tower streamed from host RAM, shared scratch buffers, INT8 hyper-connections and a slimmed
  kernel extension.
- **Sampling:** temperature 0.90 inside `<think>` and 0.6 for answers by default (`EXL3_THINK_TEMPERATURE`,
  `EXL3_ANSWER_TEMPERATURE`).

Every optimization has an environment switch to turn it off; see [`vllm_plugin/README.md`](vllm_plugin/README.md).

## Limits

- **KV quality:** against FP16 KV, `octave_k3v4` scores 0.016 mean KL (97.0% top-1 agreement) and `fp8` 0.010
  (97.6%). `fp8-48k` uses the 8-bit cache.
- **INT8 hyper-connections** add 0.0015 nats of perplexity and free ~340 MiB; `EXL3_HC_UP_INT8=0
  EXL3_HC_DOWN_INT8=0` reverts them.
- **One request at a time**, except `2x64k-host`.
- **Desktop apps** must fit in the headroom column; a heavy browser or game can push the card past 16 GB.
- **btrfs:** keep the checkpoint folder uncompressed (`chattr +m` before downloading). The n-gram table is read
  at random, and compressed extents make those reads slow.
- **Allocator:** never enable `expandable_segments` in `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`; it
  corrupts weights on this ROCm build, and the launcher refuses it.
- Untested on the 32 GB Radeon AI PRO R9700 (same gfx1201). Remote access needs TLS and access control in front.

## Documentation

- [Plugin reference](vllm_plugin/README.md): modules, kernel patches, profiles and environment switches.
- [Qwen4 notes](docs/QWEN4.md): architecture mapping, HiSparse on AMD, Octave KV, VRAM, and each optimization
  with its measurements.
- [Decode optimization log](docs/BANDWIDTH_OPTIMIZATION_PLAN.md): roofline analysis and benchmark history.

## Upstream and licensing

MIT-licensed (see [LICENSE](LICENSE)). Kernels build on [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (a ROCm port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3)). Plugin structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu); exact-row Octave and 4-bit KV attention kernels are adapted from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0). Model weights ([Qwen4-35B-A3B](https://huggingface.co/Qwen), quantized by [Mia-AiLab](https://huggingface.co/Mia-AiLab); abliterated [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) quantized at [`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB); optional [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) are downloaded separately under their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
