#!/usr/bin/env bash
# Serve Qwen3.8-27B EXL3 with vLLM main (native build) and the exl3rocm plugin, with MTP-3 speculative decoding.
#
#   ./serve.sh             32k context, int8 KV cache, vision on (~80 tok/s)      [default]
#   ./serve.sh 48k-int4    48k context, 4-bit KV cache, text-only
#   ./serve.sh 64k-int4    64k context, 4-bit KV cache, text-only
#   ./serve.sh 128k        128k context (32 GB cards, e.g. Radeon AI PRO R9700; untested)
#   ./serve.sh 256k        262k context (32 GB cards; the model's maximum; untested)
#   ./serve.sh --list      list the profiles with their VRAM figures
#   ./serve.sh 32k --generation-config vllm   extra arguments are passed to `vllm serve`
#
# Endpoint: http://127.0.0.1:8000/v1, model "qwen38-27b-exl3". Ctrl-C stops the server.
# Overrides: MODEL_DIR (default ~/models/qwen3.8-27b-exl3-11.5gb), EXL3_EXT_DIR (default ~/models/exl3ext-main),
# VENV (default <repo>/.venv-vllm), all built by vllm_plugin/tools/build_vllm_main.sh; EXL3_TEXT_ONLY=1/0 to
# skip / load the vision tower (the int4 profiles default to text-only, as measured).
# The earlier vLLM 0.28 podman route (image capicua25x/vllm-rocm-rdna4:0.28.0-rdna4) is kept as
# vllm_plugin/run_exl3_server.sh (legacy) and released as github.com/Luke458/qwen38-27b-exl3-rdna4.
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")

# ------------------------------------------------------------------------------------------------------------
# Profiles. One line each:
#   name | --max-model-len | --kv-cache-dtype | --kv-cache-memory-bytes | server peak MiB | min card MiB | vision
# "server peak" is the server's own VRAM at its highest (card total minus the desktop's baseline), used for the
# headroom check below. Measured on vLLM main (2026-12-06/07, experiments/0030 q38_*):
#   32k       14,718 MiB with vision, a 1 MP image and a 25,119-token prompt (the 4-stream stress was not run);
#   48k-int4  14,540 MiB text-only at a 36,871-token prompt;
#   64k-int4  measured 14,367 MiB text-only at 25k; 51-61k prompts were not run on main, so the check uses 14,800
#             (on vLLM 0.28 this profile peaked at 14.5-14.8 GiB text-only with 53-62k prompts).
# 128k / 256k: never run on any card. Pools sized with vLLM 0.28's KV page math (28,853,760-byte pages, 3+ spare);
# peaks estimated as the non-KV footprint + pool + prefill fp16 KV copy. main's pages hold slightly fewer tokens
# (832-token pages; 33,332 vs 35,108 tokens in the 32k pool), so if vLLM reports the pool is too small for the
# context, raise --kv-cache-memory-bytes.
# vision: "on" loads the vision tower unless EXL3_TEXT_ONLY=1; "off" sets EXL3_TEXT_ONLY=1 unless it is set to 0.
PROFILES=(
  "32k      |  32768 | int8_per_token_head | 1760000000 | 14718 |     0 | on"
  "48k-int4 |  49152 | int4_per_token_head | 1580000000 | 14540 |     0 | off"
  "64k-int4 |  65536 | int4_per_token_head | 1870000000 | 14800 |     0 | off"
  "128k     | 131072 | int8_per_token_head | 5250000000 | 18700 | 30000 | on"
  "256k     | 262144 | int8_per_token_head | 9900000000 | 23800 | 30000 | on"
)
DEFAULT_PROFILE=32k
# Common to every profile (the measured command): MTP-3, up to 4 sequences, 1,024-token prefill chunks.
MTP='{"method":"mtp","num_speculative_tokens":3}'
COMMON_ARGS=(
  --max-num-batched-tokens 1024 --mamba-ssm-cache-dtype float16 --max-num-seqs 4
  --speculative-config "$MTP"
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
)
# vLLM main turns on breakable CUDA graphs for Qwen3.5-family models on ROCm by itself: no extra flags.
# The kernel library's own expandable-segments default is off for every launcher in this repo.
export EXL3_EXPANDABLE_SEGMENTS=0
SERVED_NAME=qwen38-27b-exl3
# ------------------------------------------------------------------------------------------------------------

trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; echo "${s%"${s##*[![:space:]]}"}"; }
list_profiles() {
  printf '%-9s %8s %-20s %12s %10s  %s\n' profile context "KV cache" "KV pool MiB" "peak MiB" "notes"
  local line name ctx kvd kv peak mincard vision note
  for line in "${PROFILES[@]}"; do
    IFS='|' read -r name ctx kvd kv peak mincard vision <<< "$line"
    note="vision $(trim "$vision")"
    [ "$(trim "$mincard")" -gt 0 ] && note="$note; 32 GB cards, untested"
    printf '%-9s %8s %-20s %12s %10s  %s\n' "$(trim "$name")" "$(trim "$ctx")" "$(trim "$kvd")" \
      "$(( $(trim "$kv") / 1048576 ))" "$(trim "$peak")" "$note"
  done
}

PROFILE=${1:-$DEFAULT_PROFILE}
[ $# -gt 0 ] && shift
case "$PROFILE" in
  -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  --list) list_profiles; exit 0 ;;
  40k|64k)
    echo "the $PROFILE profile was a vLLM 0.28 profile and has not been measured on vLLM main; use 48k-int4 or" \
      "64k-int4, or the 0.28 release (github.com/Luke458/qwen38-27b-exl3-rdna4)" >&2; exit 2 ;;
esac
CTX='' KVD='' KV_BYTES='' PEAK='' MIN_TOTAL='' VISION=''
for line in "${PROFILES[@]}"; do
  IFS='|' read -r name ctx kvd kv peak mincard vision <<< "$line"
  if [ "$(trim "$name")" = "$PROFILE" ]; then
    CTX=$(trim "$ctx"); KVD=$(trim "$kvd"); KV_BYTES=$(trim "$kv"); PEAK=$(trim "$peak")
    MIN_TOTAL=$(trim "$mincard"); VISION=$(trim "$vision")
  fi
done
if [ -z "$CTX" ]; then
  echo "unknown profile '$PROFILE'; profiles:" >&2; list_profiles >&2; exit 2
fi
if [ "$VISION" = off ]; then export EXL3_TEXT_ONLY=${EXL3_TEXT_ONLY:-1}; fi

MODEL_DIR=${MODEL_DIR:-$HOME/models/qwen3.8-27b-exl3-11.5gb}
export EXL3_EXT_DIR=${EXL3_EXT_DIR:-$HOME/models/exl3ext-main}
VENV=${VENV:-$HERE/.venv-vllm}
export VENV

vram_mib() {  # prints "<used> <total>" in MiB, or nothing if rocm-smi is unavailable
  command -v rocm-smi >/dev/null || return 0
  rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {u=$NF} /Total Memory/ {t=$NF} END {if (t) print int(u/1048576), int(t/1048576)}'
}
read -r USED TOTAL < <(vram_mib) || true
if [ "$MIN_TOTAL" -gt 0 ] && [ -n "${TOTAL:-}" ] && [ "$TOTAL" -lt "$MIN_TOTAL" ]; then
  echo "the $PROFILE profile needs a 32 GB card (this one has ${TOTAL} MiB); use 32k, 48k-int4 or 64k-int4" >&2; exit 1
fi

[ -f "$MODEL_DIR/config.json" ] || { echo "model not found: $MODEL_DIR (set MODEL_DIR; download command in README.md)" >&2; exit 1; }
[ -x "$VENV/bin/vllm" ] || { echo "vLLM not found in $VENV; build it with vllm_plugin/tools/build_vllm_main.sh (or set VENV)" >&2; exit 1; }
ls "$EXL3_EXT_DIR"/exllamav3_ext*.so >/dev/null 2>&1 || {
  echo "kernel extension not found in $EXL3_EXT_DIR; build it with vllm_plugin/tools/build_vllm_main.sh" \
    "(or vllm_plugin/tools/build_ext_native.sh $EXL3_EXT_DIR), or set EXL3_EXT_DIR" >&2; exit 1; }
case "${PYTORCH_CUDA_ALLOC_CONF:-}${PYTORCH_HIP_ALLOC_CONF:-}" in
  *expandable_segments:True*|*expandable_segments:true*)
    echo "refusing to start: expandable_segments caused a GPU fault / weight corruption on this card" >&2; exit 1 ;;
esac
if (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "something is already listening on 127.0.0.1:8000 (another server?); stop it first" >&2; exit 1
fi

# VRAM check: the server's peak plus what is already in use must fit the card
if [ -n "${USED:-}" ] && [ -n "${TOTAL:-}" ]; then
  FREE_AT_PEAK=$(( TOTAL - USED - PEAK ))
  echo "VRAM: ${USED} MiB in use now; the $PROFILE profile peaks at ~${PEAK} MiB; ~${FREE_AT_PEAK} MiB spare at peak"
  if [ "$FREE_AT_PEAK" -lt 150 ]; then
    echo "warning: too little VRAM headroom for $PROFILE; close GPU-heavy apps, use EXL3_TEXT_ONLY=1, or a smaller profile" >&2
  fi
else
  echo "VRAM: rocm-smi not available, skipping the headroom check (the $PROFILE profile peaks at ~${PEAK} MiB)"
fi
if [ -n "${VLLM_API_KEY:-}" ]; then
  echo "note: VLLM_API_KEY is set in this shell, so the server requires it (Authorization: Bearer ...)"
fi

echo "starting $PROFILE profile ($CTX tokens, $KVD KV cache, vision $([ "${EXL3_TEXT_ONLY:-0}" = 1 ] && echo off || echo on))"
echo "endpoint: http://127.0.0.1:8000/v1  model: $SERVED_NAME  (ready when vLLM logs 'Application startup complete')"
exec "$HERE/vllm_plugin/run_exl3_native.sh" "$MODEL_DIR" "$SERVED_NAME" \
  "${COMMON_ARGS[@]}" --kv-cache-dtype "$KVD" --max-model-len "$CTX" --kv-cache-memory-bytes "$KV_BYTES" \
  "$@"
