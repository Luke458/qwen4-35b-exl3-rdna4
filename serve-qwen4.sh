#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (EXL3, Mia-AiLab 16 GB quant) with vLLM main and the exl3rocm plugin on a 16 GB gfx1201 card.
#
#   ./serve-qwen4.sh              64k context, text, Octave 3-4 bit KV cache     [default, most desktop headroom]
#   ./serve-qwen4.sh 128k         128k context, text, Octave KV
#   ./serve-qwen4.sh 160k         160k context, text, Octave KV (hyper-connection weights kept as EXL3, -3% decode)
#   ./serve-qwen4.sh mtp1-64k     64k context, MTP speculative decoding (fastest decode, ~80-85 tok/s)
#   ./serve-qwen4.sh vision-32k   32k context with the vision tower
#   ./serve-qwen4.sh fp8-48k      48k context, text, fp8 KV cache (the 8-bit alternative to Octave)
#   ./serve-qwen4.sh --list       list the profiles with their measured VRAM
#   ./serve-qwen4.sh 64k --generation-config vllm   extra arguments are passed to `vllm serve`
#
# Endpoint: http://127.0.0.1:8000/v1, model "qwen4-35b-a3b". Ctrl-C stops the server.
# Overrides: MODEL_DIR (default ~/models/qwen4-35b-a3b-exl3-16gb), EXL3_EXT_DIR (default ~/models/exl3ext-main),
# VENV (default <repo>/.venv-vllm); all three are produced by vllm_plugin/tools/build_vllm_main.sh and the
# download command in the README. Keep the model on uncompressed storage (README, "Limits").
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")

# ------------------------------------------------------------------------------------------------------------
# Profiles. One line each:
#   name | --max-model-len | --kv-cache-memory-bytes | server peak MiB | --kv-cache-dtype | EXL3_HC_EXL3 | mode
# mode: text   = --language-model-only, EXL3_TEXT_ONLY=1, CUDA graphs captured for batch size 1 only
#       mtp1   = text plus MTP with one draft token (graphs at vLLM's sizes: the verify step needs them)
#       vision = vision tower loaded (EXL3_TEXT_ONLY=0, images capped at 1 MP), graphs for batch size 1 only
# octave_k3v4 is vLLM's Octave KV cache (3-bit K with a 4-bit RoPE block, 4-bit V; ~1.8x the tokens of fp8 per
# byte). EXL3_HC_EXL3=down keeps the hyper-connection down-projection as EXL3 (~300 MiB lower peak, ~3% slower
# decode). "server peak" is the server's own VRAM at its highest (card peak minus the desktop's baseline) with a
# prompt near the context limit (experiments/0030-vllm-main, 2026-12-07; recall 5/5 at 62k, 125k and 155k):
#   64k         14,431 MiB  62k-token prompt          (oc_64k_safe.log)
#   128k        14,921 MiB  125k-token prompt         (oc_k3v4_128k.log)
#   160k        14,928 MiB  155k-token prompt         (oc_k3v4_160k_hc.log)
#   mtp1-64k    14,815 MiB  62k-token prompt          (oc_mtp1_64k.log)
#   vision-32k  14,810 MiB  server, with an image     (srv_oc_vis32k_hc.log)
#   fp8-48k     14,545 MiB  48.8k-token prompt        (mr_fin_48.log)
# The headroom check below allows the desktop 15,900 MiB minus the peak (15,900 MiB of the card's 16,304 is the
# line the test watchdog enforced). To add a profile, add a line here (a new mode also needs a case below).
PROFILES=(
  "64k        |  65536 |  503316480 | 14431 | octave_k3v4 | 0    | text"
  "128k       | 131072 |  943718400 | 14921 | octave_k3v4 | 0    | text"
  "160k       | 163840 | 1205862400 | 14928 | octave_k3v4 | down | text"
  "mtp1-64k   |  65536 |  629145600 | 14815 | octave_k3v4 | down | mtp1"
  "vision-32k |  32768 |  314572800 | 14810 | octave_k3v4 | down | vision"
  "fp8-48k    |  49152 |  704643072 | 14545 | fp8         | 0    | text"
)
DEFAULT_PROFILE=64k
VRAM_LIMIT_MIB=15900
CAPTURE_1='{"cudagraph_capture_sizes":[1]}'
MTP_1='{"method":"mtp","num_speculative_tokens":1}'
# Common to every profile (measured working set, experiments/0030-vllm-main):
#   one sequence; no prefix caching; 1,024-token prefill chunks.
#   --tokenizer-mode hf: vLLM's default qwen4 tokenizer mode rejects chat requests ("requires native chat
#   encoding"); in hf mode the plugin loads the checkpoint's tokenizer.json, since the checkpoint ships no
#   tokenization_qwen4.py.
COMMON_ARGS=(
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
  printf '%-11s %8s %12s %12s %9s %10s  %-6s %s\n' profile context "KV dtype" "KV pool MiB" "peak MiB" \
    "desktop" mode EXL3_HC_EXL3
  local line name ctx kv peak dtype hc mode
  for line in "${PROFILES[@]}"; do
    IFS='|' read -r name ctx kv peak dtype hc mode <<< "$line"
    peak=$(trim "$peak")
    printf '%-11s %8s %12s %12s %9s %10s  %-6s %s\n' "$(trim "$name")" "$(trim "$ctx")" "$(trim "$dtype")" \
      "$(( $(trim "$kv") / 1048576 ))" "$peak" "<=$(( VRAM_LIMIT_MIB - peak ))" "$(trim "$mode")" "$(trim "$hc")"
  done
  echo "desktop: VRAM other apps may use (MiB) while the server is at its peak, keeping the card under ${VRAM_LIMIT_MIB} MiB"
}

PROFILE=${1:-$DEFAULT_PROFILE}
[ $# -gt 0 ] && shift
case "$PROFILE" in
  -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  --list) list_profiles; exit 0 ;;
esac
CTX='' KV_BYTES='' PEAK='' KV_DTYPE='' HC='' MODE=''
for line in "${PROFILES[@]}"; do
  IFS='|' read -r name ctx kv peak dtype hc mode <<< "$line"
  if [ "$(trim "$name")" = "$PROFILE" ]; then
    CTX=$(trim "$ctx"); KV_BYTES=$(trim "$kv"); PEAK=$(trim "$peak"); KV_DTYPE=$(trim "$dtype")
    HC=$(trim "$hc"); MODE=$(trim "$mode")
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
if [ -n "${EXL3_HC_EXL3:-}" ] && [ "$EXL3_HC_EXL3" != "$HC" ]; then
  echo "note: EXL3_HC_EXL3=$EXL3_HC_EXL3 from the environment replaces the profile's $HC; the peak below no longer applies"
fi
export EXL3_HC_EXL3=${EXL3_HC_EXL3:-$HC}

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
  ALLOWED=$(( VRAM_LIMIT_MIB - PEAK ))
  echo "VRAM: ${USED} MiB in use by other apps now; the $PROFILE profile peaks at ~${PEAK} MiB, which leaves" \
    "${ALLOWED} MiB for them under ${VRAM_LIMIT_MIB} MiB (card total ${TOTAL} MiB)"
  if [ "$USED" -gt "$ALLOWED" ]; then
    echo "warning: too little VRAM headroom for $PROFILE; close GPU-heavy apps or use a profile with a lower peak" \
      "(./serve-qwen4.sh --list)" >&2
  fi
else
  echo "VRAM: rocm-smi not available, skipping the headroom check (the $PROFILE profile peaks at ~${PEAK} MiB)"
fi
if [ -n "${VLLM_API_KEY:-}" ]; then
  echo "note: VLLM_API_KEY is set in this shell, so the server requires it (Authorization: Bearer ...)"
fi

echo "starting $PROFILE profile ($CTX tokens, $MODE, $KV_DTYPE KV); ~30 s with the checkpoint in the page cache, longer from a cold disk"
echo "endpoint: http://127.0.0.1:8000/v1  model: $SERVED_NAME  (ready when vLLM logs 'Application startup complete')"
exec "$HERE/vllm_plugin/run_exl3_native.sh" "$MODEL_DIR" "$SERVED_NAME" \
  "${COMMON_ARGS[@]}" "${MODE_ARGS[@]}" --kv-cache-dtype "$KV_DTYPE" --max-model-len "$CTX" --kv-cache-memory-bytes "$KV_BYTES" "$@"
