# Qwen4-35B-A3B EXL3 on RDNA4 (vLLM main)

Local serving of **Qwen4-35B-A3B** as an EXL3 quant
([Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)) on a single
**AMD Radeon RX 9070 XT (gfx1201, 16 GB)** through vLLM main: an OpenAI-compatible server with reasoning,
tool calls, vision, **256k-token context**, and **~209 tok/s speculative decoding (up to ~298 tok/s on math / 276 tok/s on code)** on a 16 GB card that also drives a desktop.

## Highlights

- **Near-roofline RDNA4 decode (`0001`–`0013` kernel patches + Triton fusions):**
  - **Plain single-stream decode:** **137.6 tok/s** offline (with `gdn_decode_fused` + `in_proj_ba` fold, deferred MoE combine, `w8a16_rows`, and patch `0011` rotation overlap; up from 129.3 tok/s with `0001`–`0010`).
  - **MTP-2 / MTP-3 speculative decoding:** **208.1–208.7 tok/s** overall (**255 tok/s code, 269 tok/s math**, `11.2–12.9 ms/step`, `12.46 GiB` weights) on GPU-only KV; at full **256k host KV + vision**, `vision-mtp2-256k-host` reaches **180.6 tok/s** median (**212.2 tok/s code**) and `vision-mtp3-256k-host` reaches **229.5 tok/s code / 211.1 tok/s at 137k** (`14,367 MiB` KFD) — powered by streaming-LDS heterogeneous multi-row GEMV (`MR=2/4/6/8/16`, `lm_head` at up to **610 GB/s**), fused shared+deduplicated-routed multi-token MoE (`0008`), fused single-launch GDN decode (`gdn_decode_fused.py`), and our L2-scratch HiSparse residency resolver (`hisparse_resolver.py`).
  - **DFlash2 speculative decoding (`N=5`):** **198.7 tok/s** overall (**275.9 tok/s code, 298.2 tok/s math**, `14.74 ms/step`, `12.37 GiB` weights, `14,645 MiB` server peak) on GPU KV, and now **full 256k / 128k host KV + vision** (`vision-dflash2-256k-host`: **221.5 tok/s code**, `14,506 MiB` KFD; `vision-dflash2-128k-host` on Unbound `2.92 bpw`: **277.0 tok/s code**, `14,820 MiB` KFD, 102k needle PASS) — quantizing all 33 dense drafter linears to single-kernel W8A16 G128 INT8 (-256 MiB VRAM, 3.8× faster drafter GEMMs), pruning `compute_candidates` to the target's draft vocabulary (`-0.74 ms/step`), and eliminating tap clones.
- **Zero-loss VRAM reclamation (`-469 MiB` @ 256k, `-367 MiB` @ 128k):** Host-init streamed vision, elided HiSparse Octave shadow tables (`-50 MiB`), slim shared-prefill exact ring (`-37 MiB`), `RECON_SLICE_N=8192` (`-36 MiB`), shared graph-capture stream, RDNA4 Triton top-k/top-p sampler & HiSparse sort (`-37 to -64 MiB` non-torch `torch.sort` code objects), packed FP8 QSA indexer (`-64 / -128 MiB` at `+0.0005` long-context KL), PyTorch `hipBLASLt` prefill GEMMs (`-42 MiB` rocBLAS/workspace) + shared MoE prefill buffer (`-32 MiB`), and slim serving extension patch `0012` (`-24 MiB` fatbin/locks). Frees ~7.3 full `3/3/3` EXL3 expert layers (`64 MiB/layer`) of headroom on a 16 GB card.
- **Full 256k context on 16 GB:** vLLM's Octave KV cache (`octave_k3v4`, 3–4 bits/value) with attention K/V kept in 2 GiB of pinned host RAM (vLLM HiSparse wired for AMD by this repo). Recall of five hidden vault codes is 5/5 at 258k tokens.
- **Fast follow-up turns:** prefix caching in all `*-host` profiles (`1.6–2.0 s` to start a follow-up turn after a 258k-token conversation).
- **Default: vision + MTP-3 + full 256k context** (`vision-mtp3-256k-host`): 1 MP images, MTP-3 via our L2-scratch HiSparse resolver (**229.5–250.6 tok/s** code, **211.1 tok/s** decode at 137k), full `262,144`-token context with host K/V and prefix caching, **`14,367 MiB` KFD (`14,533 MiB` server peak, ~1.37 GiB desktop headroom)** on Mia-AiLab (`14,841 MiB` KFD on Unbound `2.92 bpw`). `vision-mtp2-256k-host` (`14,290 MiB` fdinfo) and `vision-mtp2-128k-host` (`14,176 MiB` fdinfo) remain available for extra desktop headroom.
- **Vision & concurrency:** 1 MP images up to 256k context (`vision-256k-host`, streaming weights from pinned host RAM at ~1 s/image and ~10 MiB idle VRAM), and two parallel requests (`2x64k-host`, 151+ tok/s combined).
- **Checkpoints:**
  - **Stock (`2.67 bpw`):** Mia-AiLab's upgraded quant of 2026-12-06 (KL to BF16 -20%; held-out perplexity -1.1%) with Qwen's updated MTP head of 2026-12-07 spliced in ([details](docs/QWEN4.md#checkpoint-upgrade-2026-12-08)).
  - **Abliterated / Unbound (`2.92 bpw`, ready-to-serve):** [`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB) — quantized with ExLlamaV3 `v1.7.1` (`27 × (3,3,3) + 13 × (2,2,3)`, `6 bpw` head, `mcg`, `--scaled_hessian`, baked-in `2026-12-07` MTP head, raw BF16 PLE) from **Qwen4-35B-A3B-Unbound by nokeep** ([nokeep.ai](https://nokeep.ai), `v1.1`). Verified on RX 9070 XT at **250.6 tok/s** code / **180.4 tok/s** median with default `vision-mtp3-256k-host` (`14,841 MiB` KFD, 137k needle PASS) and **277.0 tok/s** code with `vision-dflash2-128k-host` (`14,820 MiB` KFD, 102k needle PASS; `serve-qwen4.sh` auto-adjusts the VRAM headroom check for the `+473 MiB` denser weights and reads optional gitignored `.env.local` for persistent `MODEL_DIR=...`).
- **Phase-aware sampling & server hygiene:** `serve-qwen4.sh` defaults to `0.90` temperature inside `<think>` (`EXL3_THINK_TEMPERATURE`, zero-sync GPU scaling in `phase_temperature.py`) and `0.6` for final answers (`EXL3_ANSWER_TEMPERATURE`), disables ROCm profiler idle CPU spin (`ROCPROFILER_REGISTER_ENABLED=0`), and tees server logs to `~/.cache/vllm-main-exl3/serve.log`.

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

# 2. Download a tested checkpoint (53–56 GB). On btrfs, disable compression before downloading (`chattr +m`):
#    Option A — Stock Qwen4 (Mia-AiLab 2.67 bpw + splice Qwen's updated 2026-12-07 MTP head):
#    mkdir -p ~/models/qwen4-35b-a3b-exl3-16gb-mia && chattr +m ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
  --revision 550992c508ef102309bb4e80b0c2bc3053c1a780 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb-mia
uvx --from huggingface_hub hf download turboderp/Qwen4-35B-A3B-exl3 mtp3.safetensors \
  --revision 09730264559e1fefd927d2b69dc8470a619619c7 --local-dir ~/models/qwen4-mtp-head
python3 vllm_plugin/tools/splice_mtp_head.py ~/models/qwen4-35b-a3b-exl3-16gb-mia \
  ~/models/qwen4-mtp-head/mtp3.safetensors ~/models/qwen4-35b-a3b-exl3-16gb

#    Option B — Abliterated / Unbound (Luke6allo 2.92 bpw EXL3, 2026-12-07 MTP head baked in — no splicing needed):
#    mkdir -p ~/models/qwen4-35b-a3b-unbound-exl3-16gb && chattr +m ~/models/qwen4-35b-a3b-unbound-exl3-16gb
# uvx --from huggingface_hub hf download Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB \
#   --local-dir ~/models/qwen4-35b-a3b-unbound-exl3-16gb
# MODEL_DIR=~/models/qwen4-35b-a3b-unbound-exl3-16gb ./serve-qwen4.sh                 # 256k (desktop <= ~950 MiB)
# MODEL_DIR=~/models/qwen4-35b-a3b-unbound-exl3-16gb ./serve-qwen4.sh vision-mtp2-128k-host     # extra desktop headroom
# MODEL_DIR=~/models/qwen4-35b-a3b-unbound-exl3-16gb ./serve-qwen4.sh vision-dflash2-128k-host  # 277 code tok/s, ~1 GiB headroom

# Optional (for *dflash2* profiles): download the DFlash2 drafter (~0.8 GB)
uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir ~/models/qwen4-35b-a3b-dflash2

# 3. Serve (--list prints all profiles and desktop VRAM headroom)
./serve-qwen4.sh                           # default: vision-mtp3-256k-host (images, MTP-3 230-251 code tok/s, 256k, PC)
./serve-qwen4.sh vision-mtp2-256k-host     # 256k + images + MTP-2 (~181 tok/s, +85 MiB extra desktop headroom)
./serve-qwen4.sh vision-dflash2-256k-host  # 256k + images + DFlash2 N=5 INT8 (L2 HiSparse resolver)
./serve-qwen4.sh mtp3-64k                  # fastest GPU-only all-round (~209 tok/s, 64k context)
./serve-qwen4.sh dflash2-16k               # fastest GPU-only code & math (~276 code / 298 math tok/s)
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
- `vision-mtp3-256k-host` *(default)*: **all features at full context with MTP-3** — 1 MP images, MTP-3 via our L2-scratch HiSparse resolver (`278 KiB` scratch / `4.1 KiB` LDS): **229.5 tok/s** code / **174.3 tok/s** median / **211.1 tok/s** at 137k on Mia (`14,367 MiB` KFD, `14,533 MiB` server peak, **1,365 MiB** desktop headroom), and **250.6 tok/s** code / **180.4 tok/s** median on Unbound `2.92 bpw` (`14,841 MiB` KFD, 137k needle PASS, `2.24 s` cached follow-up).
- `vision-mtp2-256k-host`: same 256k + images with MTP-2 (**180.6 tok/s** median served decode, **212.2 tok/s** code, `1.8–2.0 s` follow-ups at 258k, 5/5 needle), `14,290 MiB` fdinfo (`14,448 MiB` server peak, **1,450 MiB** desktop headroom).
- `vision-dflash2-256k-host` / `vision-dflash2-128k-host`: **256k or 128k + images + DFlash2 `N=5` INT8** via our L2-scratch HiSparse resolver (`410 KiB` scratch / `4.9 KiB` LDS): **221.5 tok/s** code / **180.4 tok/s** at 137k (`0.81 s` cached follow-up, `14,506 MiB` KFD / `14,531 MiB` server peak) on stock Mia, and **277.0 tok/s** code / **175.8 tok/s** at 102k (`14,820 MiB` KFD) on Unbound `2.92 bpw` at 128k.
- `vision-mtp2-128k-host`: the same as default at full `131,072` tokens (**180.2 tok/s** served, 128k needle 5/5, `1.6–2.2 s` follow-ups), `14,176 MiB` fdinfo (`14,410 MiB` server peak, **1,490 MiB** desktop headroom).
- `mtp3-64k`: **best all-round** — **208.7 tok/s** overall (255 code / 269 math), 64k GPU KV, 1,039 MiB desktop headroom.
- `mtp2-64k`: **lowest step latency** — **208.1 tok/s** overall (`11.24 ms/step`), strong even on low-acceptance creative prose.
- `dflash2-16k`: **fastest for code & math** — **198.7 tok/s** overall, **275.9 code / 298.2 math**, 1,255 MiB desktop headroom.
- `mtp2-128k-host`: **fast long context, text only** — MTP-2 + full 128k context in 2 GiB pinned host RAM + prefix caching.
- `256k-host`: **maximum context with most headroom** — full 256k context, no MTP, prefix caching, 1,470+ MiB desktop headroom.
- `vision-256k-host`: 256k context + 1 MP images (streamed GPU vision tower).
- `2x64k-host`: two concurrent requests (64k each, prefix caching).
- `64k` / `fp8-48k`: conservative GPU-only profiles with no HiSparse and maximum desktop headroom.

### Speculative Decode Profiles

| Profile | Context | Spec Method | KV Pool | Measured Decode | Server Peak (fdinfo) | Desktop Headroom |
|---|---:|---|---|---|---|---:|
| `vision-mtp3-256k-host` *(default)* | 262,144 | MTP-3 (`[1,4]`) | Octave + FP8 idx, 630 MiB GPU + 2 GiB host, PC | **174–180 med / 230–251 code** (**211 @ 137k**) + images | 14,535 MiB (**14,367**; Unbound **14,841**) | **1,365 MiB** |
| `vision-mtp2-256k-host` | 262,144 | MTP-2 (`[1,3]`) | Octave + FP8 idx, 600 MiB GPU + 2 GiB host, PC | **180.6 tok/s served** (212 code) + 1 MP images | 14,450 MiB (**14,290**) | **1,450 MiB** |
| `vision-dflash2-256k-host` | 262,144 | DFlash2 `N=5` INT8 (`[1,6]`) | Octave + FP8 idx, 750 MiB GPU + 2 GiB host, PC | **157.1 tok/s served** (**222 code** / 180 @ 137k) + images | 14,535 MiB (**14,506**) | **1,365 MiB** |
| `vision-dflash2-128k-host` | 131,072 | DFlash2 `N=5` INT8 (`[1,6]`) | Octave + FP8 idx, 692 MiB GPU + 2 GiB host, PC | **277 code / 176 @ 102k** (Unbound `2.92 bpw`) + images | ~14,415 MiB (Unbound **14,820**) | **1,485 MiB** |
| `vision-mtp2-128k-host` | 131,072 | MTP-2 (`[1,3]`) | Octave + FP8 idx, 548 MiB GPU + 2 GiB host, PC | **180.2 tok/s served** (212 code) + 1 MP images | 14,410 MiB (**14,176**) | **1,490 MiB** |
| `mtp2-128k-host` | 131,072 | MTP-2 (`[1,3]`) | Octave + FP8 idx, 548 MiB GPU + 2 GiB host, PC | ~180 tok/s served (text-only) | ~14,410 MiB | ~1,490 MiB |
| `mtp3-64k` | 65,536 | MTP-3 (`[1,4]`) | Octave, 600 MiB GPU | **208.7 tok/s** offline (255 code / 269 math) | 14,861 MiB | 1,039 MiB |
| `mtp2-64k` | 65,536 | MTP-2 (`[1,3]`) | Octave, 600 MiB GPU | **208.1 tok/s** offline (239 code / 245 math) | 14,860 MiB | 1,040 MiB |
| `dflash2-16k` | 16,384 | DFlash2 `N=5` INT8 (`[1,6]`) | Octave, 648 MiB GPU | **198.7 tok/s** offline (**276 code / 298 math**) | 14,645 MiB | 1,255 MiB |
| `dflash2-n7-16k` | 16,384 | DFlash2 `N=7` INT8 (`[1,8]`) | Octave, 829 MiB GPU | **174.1 tok/s** offline (260 code / 288 math) | 14,857 MiB | 1,043 MiB |
| `mtp4-32k` | 32,768 | MTP-4 (`[1,5]`) | Octave, 648 MiB GPU | **199.8 tok/s** offline (246 code / 256 math) | 14,948 MiB | 952 MiB |
| `mtp1-64k` | 65,536 | MTP-1 (`[1,2]`) | Octave, 600 MiB GPU | single-draft MTP | 14,705 MiB | 1,195 MiB |
| `mtp1-128k-host` | 131,072 | MTP-1 (`[1,2]`) | Octave + FP8 idx, 440 MiB GPU + 2 GiB host, PC | single-draft MTP + 128k | 14,944 MiB | 956 MiB |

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

**MTP-3 and DFlash2 with HiSparse (L2-scratch residency resolver):** Stock vLLM keeps HiSparse's union hash table and compacted LRU array in LDS, which on RDNA4's 64 KiB LDS caps Qwen4 at 3 query rows (MTP-2, `device_buffer_size <= 6,153`) and blocks MTP-3 (`q=4`) and DFlash2 (`q=6`). Our custom HIP kernel [`exl3rocm/csrc/hisparse_resolver/resolver.hip`](vllm_plugin/exl3rocm/csrc/hisparse_resolver/resolver.hip) (installed by [`hisparse_resolver.py`](vllm_plugin/exl3rocm/hisparse_resolver.py), disable with `EXL3_HISPARSE_L2_RESOLVER=0`) moves those tables into `< 0.5 MiB` of per-request L2-hot global scratch with RDNA4 workgroup/SE fences, dropping dynamic LDS to **2.3–4.9 KiB** (`40 µs` for MTP-3, `54 µs` for DFlash2 `N=5`, bit-exact vs stock LDS and CPU reference). `serve-qwen4.sh` aligns hot buffers to the `2,176`-token HMA block size (`6,528` / `10,880` / `13,056` rows for MTP-2 / MTP-3 / DFlash2 `N=5`).

## Architecture & Key Optimizations

- **EXL3 RDNA4 Kernel Patch Series (`vllm_plugin/patches/exl3-fork/0001`–`0013`):**
  - `0001`–`0006`: Barrier-free `fdot2` GEMV core, multi-row verify GEMV, graph-safe fused Hadamards, AMD lane-0 block-reduction fix, and fused multi-row GEMV (`exl3_gemv_mr_fused`).
  - `0007`: RDNA4 issue-rate trellis decode (inline asm 16-bit codebook hash, `v_bfe_u32` bitfields, ping-pong software-pipelined trellis loads, VALU-only DPP Hadamard butterflies).
  - `0008`: Streaming-LDS heterogeneous flat-block `exl3_gemv_mr_fused` (`MR=2/4/6/8/16`, grid-aware streaming threshold, `0007` pipelining, up to **610 GB/s** on `lm_head`), plus graph-safe multi-token MoE expert deduplication (`exl3_mgemv_dedup`) and **fused shared+deduplicated-routed multi-token MoE** (`exl3_mgemv_dedup_shared`, 2 HIP launches for `T=2..8` with LDS `had_in`, on-the-fly SiLU-mul, completion-counter `had_out`, and streaming `5–8 KiB` LDS on `T >= 5`).
  - `0009` & `0010`: 1-token fused shared+routed MoE (`exl3_moe_shared_mgemv`) and 1-token mixed-width grouped GEMV (`exl3_gemv_groups`).
  - `0011` & `0012`: Rotation-overlap prefetch + 8-tile 2–3-bit grouping (`0011`), and slim serving extension (`0012`, `EXL3_SLIM_SERVING=1`, dropping 52 unused cooperative GEMM/quantizer TUs and shrinking lock/workspace pools for **`-24 MiB`** permanent non-torch VRAM and 2× faster builds).
  - `0013`: Segment multi-token MoE kernel (`exl3_moe_seg_kernel` behind `exl3_mgemv_dedup_shared`): one block per 128-column segment rotates each input chunk once for all its tiles, register-ring trellis loads, in-block output Hadamard, `fdot2` up to 4 rows and gfx12 WMMA from 5, verify windows up to `T=16`; MoE 30–50% faster per layer, DFlash2 `N=7` **+7.7%**, MTP-3 **+4.4%**, two concurrent spec requests **+18.6%** (`EXL3_MOE_SEG=0` to disable).
- **Triton, Decode & VRAM Optimizations (`vllm_plugin/exl3rocm/`):**
  - Single-launch fused GDN decode (`gdn_decode_fused.py`, conv1d + delta-rule + gated RMSNorm + `in_proj_ba` with zero-spill HMA stride alignment), deferred MoE combine fused into `hc_combine_norm`, single-kernel W8A16 G128 INT8 Triton WMMA + rows kernel (`w8a16_linear.py`) backing DFlash2's 33 dense linears and Qwen4's 81 `hc_down` layers, single-block `moe_route_dedup`, fused QSA indexer prepare + `mul_sigmoid` gate, and draft-vocab pruned DFlash2 `compute_candidates`.
  - VRAM reclamation & HiSparse (`vram_opt.py`, `topk_topp_rdna4.py`, `hisparse_qsa.py`, `hisparse_resolver.py` / `csrc/hisparse_resolver/resolver.hip`, `octave.py`, `phase_temperature.py`, `ops.py`, `moe_ops.py`, `vision_stream.py`): L2-scratch HiSparse residency resolver lifting RDNA4's 64 KiB LDS cap (unlocking 256k MTP-3 and DFlash2 `N=5`), 64-split RDNA4 Triton top-k/top-p sampler & HiSparse int32 sort (`112.8 µs`, avoids `torch.sort` code objects), packed FP8 QSA indexer (`indexer_kv_dtype="fp8"`), elided HiSparse Octave shadow tables, slim shared-prefill exact ring (`44.2 → 6.84 MiB`), PyTorch `hipBLASLt` prefill GEMMs (`torch.mm`/`torch.bmm`, eliminating rocBLAS + `DevCtx::get_ws`), shared MoE prefill buffer, `RECON_SLICE_N=8192`, shared graph-capture stream, zero-sync phase-aware `<think>` temperature scaling, and host-constructed streamed vision weights.
  - Every optimization ships with a `=0` environment kill switch and bitwise/KL verification (details in [`vllm_plugin/README.md`](vllm_plugin/README.md), [`docs/QWEN4.md`](docs/QWEN4.md), and [`docs/BANDWIDTH_OPTIMIZATION_PLAN.md`](docs/BANDWIDTH_OPTIMIZATION_PLAN.md)).

## Limits

- **KV quality:** Measured against FP16 KV over 17k decode positions, `octave_k3v4` scores 0.016 mean KL (97.0% top-1 agreement) vs 0.010 (97.6%) for `fp8`. Use `fp8-48k` if you prefer an 8-bit cache.
- **INT8 hyper-connections:** Default `EXL3_HC_UP_INT8=1` + `EXL3_HC_DOWN_INT8=1` shifts 24,356-token perplexity from `4.3566` to `4.3632` (+0.15% / +0.0015 nats) while freeing ~340 MiB VRAM. Set `EXL3_HC_UP_INT8=0 EXL3_HC_DOWN_INT8=0` (or `EXL3_HC_EXL3=down`) to revert.
- **Concurrency & prefix caching:** Single active request except `2x64k-host`; prefix caching is enabled only in `*-host` profiles (HiSparse is experimental in vLLM main).
- **Desktop headroom:** Profiles leave ~950–1,630 MiB for other GPU apps (`vision-mtp2-256k-host`: **1,450 MiB** against server peak / **1,610 MiB** against fdinfo); heavy browsers/games can still push past 16 GB.
- **Compressed storage:** Keep the 38 GiB mmap'd n-gram table uncompressed (`chattr +m` on btrfs before downloading) so cold random 4 KiB reads do not trigger zstd extent decompression.
- **Allocator:** Never enable `expandable_segments` (`PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`); it corrupts live weights on this ROCm build and the launcher refuses it.
- **32 GB cards (Radeon AI PRO R9700, same gfx1201):** Untested; the build should work unchanged with much larger GPU KV pools.
- Single GPU, loopback-bound by default; remote exposure requires TLS and access control.

## Documentation

- [Bandwidth optimization plan & benchmark log](docs/BANDWIDTH_OPTIMIZATION_PLAN.md): full Phase 1–4 roofline analysis, kernel microbenchmarks, perplexity checks, and end-to-end progression from 92 → 209 tok/s (298 tok/s math).
- [Plugin reference & environment switches](vllm_plugin/README.md): every module, fork patch `0001`–`0013`, Qwen3.8-27B profiles, and kill switches.
- [Qwen4 technical notes](docs/QWEN4.md): architecture mapping, HiSparse on AMD, Octave KV, checkpoint upgrade, and bugs fixed.
- [Standalone server](docs/STANDALONE.md), [kernel status](docs/STATUS.md), [optimisation notes](docs/OPTIMIZATION.md), [decode trace](docs/DECODE_TRACE.md).

## Upstream and Licensing

MIT-licensed (see [LICENSE](LICENSE)). Kernels build on [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (a ROCm port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3)). Plugin structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu); exact-row Octave and 4-bit KV attention kernels are adapted from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0). Model weights ([Qwen4-35B-A3B](https://huggingface.co/Qwen), quantized by [Mia-AiLab](https://huggingface.co/Mia-AiLab); abliterated [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) quantized at [`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB); optional [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) are downloaded separately under their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
