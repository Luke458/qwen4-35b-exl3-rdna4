#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (EXL3, Mia-AiLab 16 GB quant) with vLLM main and the exl3rocm plugin on a 16 GB gfx1201 card.
#
#   ./serve-qwen4.sh              36k context, text only                       [default]
#   ./serve-qwen4.sh 48k          48k context, text only (needs a desktop of ~1.1 GiB VRAM or less)
#   ./serve-qwen4.sh 32k          32k context, text only (most headroom)
#   ./serve-qwen4.sh mtp1-16k     16k context, MTP speculative decoding (fastest decode, ~82-90 tok/s)
#   ./serve-qwen4.sh vision-16k   16k context with the vision tower (desktop ~0.8 GiB VRAM or less)
#   ./serve-qwen4.sh --list       list the profiles with their measured VRAM
#   ./serve-qwen4.sh 36k --generation-config vllm   extra arguments are passed to `vllm serve`
#
# Endpoint: http://127.0.0.1:8000/v1, model "qwen4-35b-a3b". Ctrl-C stops the server.
# Overrides: MODEL_DIR (default ~/models/qwen4-35b-a3b-exl3-16gb), EXL3_EXT_DIR (default ~/models/exl3ext-main),
# VENV (default <repo>/.venv-vllm); all three are produced by vllm_plugin/tools/build_vllm_main.sh and the
# download command in the README. Keep the model on uncompressed storage (README, "Limits").
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")

# ------------------------------------------------------------------------------------------------------------
# Profiles. One line each:  name | --max-model-len | --kv-cache-memory-bytes | server peak MiB | mode
# mode: text   = --language-model-only, EXL3_TEXT_ONLY=1, CUDA graphs captured for batch size 1 only (-56 MiB)
#       mtp1   = text plus MTP with one draft token (graphs at vLLM's sizes: the verify step needs them)
#       vision = vision tower loaded (EXL3_TEXT_ONLY=0, images capped at 1 MP), graphs for batch size 1 only
# "server peak" is the server's own VRAM at its highest (card total minus the desktop's baseline), used for
# the headroom check below (experiments/0030, 2026-12-07, all with fp8 KV and HSA_SCRATCH_SINGLE_LIMIT):
#   36k         14,722 MiB with a 34,893-token prompt
#   48k         14,954 MiB with a 48,841-token prompt (14,550 with 3.5k-token prompts)
#   32k         not re-measured with the scratch limit and capture sizes; 14,787 MiB was measured without them
#               (31,406-token prompt), so this is an upper bound
#   mtp1-16k    14,872 MiB (server, 3.5k-token prompts)
#   vision-16k  15,085 MiB (server, with an image); a run next to a 0.8 GiB desktop crossed 15,900 MiB card use
# To add a profile, add a line here (a new mode also needs a case below).
PROFILES=(
  "36k        | 36864 | 603979776 | 14722 | text"
  "48k        | 49152 | 704643072 | 14954 | text"
  "32k        | 32768 | 536870912 | 14787 | text"
  "mtp1-16k   | 16384 | 503316480 | 14872 | mtp1"
  "vision-16k | 16384 | 352321536 | 15085 | vision"
)
DEFAULT_PROFILE=36k
CAPTURE_1='{"cudagraph_capture_sizes":[1]}'
MTP_1='{"method":"mtp","num_speculative_tokens":1}'
# Common to every profile (measured working set, experiments/0030-vllm-main):
#   fp8 KV cache; one sequence; no prefix caching; 1,024-token prefill chunks.
#   --tokenizer-mode hf: vLLM's default qwen4 tokenizer mode rejects chat requests ("requires native chat
#   encoding"); in hf mode the plugin loads the checkpoint's tokenizer.json, since the checkpoint ships no
#   tokenization_qwen4.py.
COMMON_ARGS=(
  --kv-cache-dtype fp8
  --max-num-seqs 1 --no-enable-prefix-caching --max-num-batched-tokens 1024
  --tokenizer-mode hf
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
)
# breakable CUDA graphs: vLLM main's default torch.compile + piecewise graphs need ~1 GiB more and do not fit
export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
# the kernel library would turn on expandable segments, which corrupted weights on this ROCm build
export EXL3_EXPANDABLE_SEGMENTS=0
# ROCr reserves ~140 MiB of scratch per queue; a 32 MiB cap saves ~110 MiB at no measured speed cost
# (0 saves ~150 MiB but cut decode to 59-69 tok/s)
export HSA_SCRATCH_SINGLE_LIMIT=${HSA_SCRATCH_SINGLE_LIMIT:-33554432}
SERVED_NAME=qwen4-35b-a3b
# ------------------------------------------------------------------------------------------------------------

trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; echo "${s%"${s##*[![:space:]]}"}"; }
list_profiles() {
  printf '%-11s %8s %12s %10s  %s\n' profile context "KV pool MiB" "peak MiB" mode
  local line name ctx kv peak mode
  for line in "${PROFILES[@]}"; do
    IFS='|' read -r name ctx kv peak mode <<< "$line"
    printf '%-11s %8s %12s %10s  %s\n' "$(trim "$name")" "$(trim "$ctx")" "$(( $(trim "$kv") / 1048576 ))" \
      "$(trim "$peak")" "$(trim "$mode")"
  done
}

PROFILE=${1:-$DEFAULT_PROFILE}
[ $# -gt 0 ] && shift
case "$PROFILE" in
  -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  --list) list_profiles; exit 0 ;;
esac
CTX='' KV_BYTES='' PEAK='' MODE=''
for line in "${PROFILES[@]}"; do
  IFS='|' read -r name ctx kv peak mode <<< "$line"
  if [ "$(trim "$name")" = "$PROFILE" ]; then
    CTX=$(trim "$ctx"); KV_BYTES=$(trim "$kv"); PEAK=$(trim "$peak"); MODE=$(trim "$mode")
  fi
done
if [ -z "$CTX" ]; then
  echo "unknown profile '$PROFILE'; profiles:" >&2; list_profiles >&2; exit 2
fi
case "$MODE" in
  text)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --compilation-config "$CAPTURE_1") ;;
  mtp1)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --speculative-config "$MTP_1") ;;
  vision) export EXL3_TEXT_ONLY=0; MODE_ARGS=(--compilation-config "$CAPTURE_1") ;;
  *) echo "profile $PROFILE has an unknown mode '$MODE'" >&2; exit 2 ;;
esac

MODEL_DIR=${MODEL_DIR:-$HOME/models/qwen4-35b-a3b-exl3-16gb}
export EXL3_EXT_DIR=${EXL3_EXT_DIR:-$HOME/models/exl3ext-main}
VENV=${VENV:-$HERE/.venv-vllm}
export VENV

[ -f "$MODEL_DIR/config.json" ] || { echo "model not found: $MODEL_DIR (set MODEL_DIR; download command in README.md)" >&2; exit 1; }
if ! grep -q '"Qwen4MoeForConditionalGeneration"' "$MODEL_DIR/config.json"; then
  echo "warning: $MODEL_DIR is not a Qwen4MoeForConditionalGeneration checkpoint; these profiles are sized for" \
    "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB" >&2
fi
[ -x "$VENV/bin/vllm" ] || { echo "vLLM not found in $VENV; build it with vllm_plugin/tools/build_vllm_main.sh (or set VENV)" >&2; exit 1; }
ls "$EXL3_EXT_DIR"/exllamav3_ext*.so >/dev/null 2>&1 || {
  echo "kernel extension not found in $EXL3_EXT_DIR; build it with vllm_plugin/tools/build_vllm_main.sh" \
    "(or vllm_plugin/tools/build_ext_native.sh $EXL3_EXT_DIR), or set EXL3_EXT_DIR" >&2; exit 1; }
case "${PYTORCH_CUDA_ALLOC_CONF:-}${PYTORCH_HIP_ALLOC_CONF:-}" in
  *expandable_segments:True*|*expandable_segments:true*)
    echo "refusing to start: expandable_segments in PYTORCH_*_ALLOC_CONF corrupted weights on this ROCm build" >&2; exit 1 ;;
esac
if (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "something is already listening on 127.0.0.1:8000 (another server?); stop it first" >&2; exit 1
fi

vram_mib() {  # prints "<used> <total>" in MiB, or nothing if rocm-smi is unavailable
  command -v rocm-smi >/dev/null || return 0
  rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {u=$NF} /Total Memory/ {t=$NF} END {if (t) print int(u/1048576), int(t/1048576)}'
}
read -r USED TOTAL < <(vram_mib) || true
if [ -n "${USED:-}" ] && [ -n "${TOTAL:-}" ]; then
  FREE_AT_PEAK=$(( TOTAL - USED - PEAK ))
  echo "VRAM: ${USED} MiB in use now; the $PROFILE profile peaks at ~${PEAK} MiB; ~${FREE_AT_PEAK} MiB spare at peak"
  if [ "$FREE_AT_PEAK" -lt 150 ]; then
    echo "warning: too little VRAM headroom for $PROFILE; close GPU-heavy apps or use a smaller profile" >&2
  fi
else
  echo "VRAM: rocm-smi not available, skipping the headroom check (the $PROFILE profile peaks at ~${PEAK} MiB)"
fi
if [ -n "${VLLM_API_KEY:-}" ]; then
  echo "note: VLLM_API_KEY is set in this shell, so the server requires it (Authorization: Bearer ...)"
fi

echo "starting $PROFILE profile ($CTX tokens, $MODE); ~30 s with the checkpoint in the page cache, longer from a cold disk"
echo "endpoint: http://127.0.0.1:8000/v1  model: $SERVED_NAME  (ready when vLLM logs 'Application startup complete')"
exec "$HERE/vllm_plugin/run_exl3_native.sh" "$MODEL_DIR" "$SERVED_NAME" \
  "${COMMON_ARGS[@]}" "${MODE_ARGS[@]}" --max-model-len "$CTX" --kv-cache-memory-bytes "$KV_BYTES" "$@"
