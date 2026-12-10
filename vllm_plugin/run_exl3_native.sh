#!/usr/bin/env bash
# Serve an EXL3 checkpoint with vLLM main from a native venv + the exl3rocm plugin (no container).
#   run_exl3_native.sh <model-dir> <served-name> [extra vllm serve args...]
# VENV: venv with vLLM main and the plugin installed (default <repo>/.venv-vllm); nothing is installed here.
# EXL3_EXT_DIR: exllamav3_ext*.so built against the venv's torch (default ~/models/exl3ext-main,
# vllm_plugin/tools/build_ext_native.sh). Binds 127.0.0.1:8000 only. fp16 activations. Vision on unless
# EXL3_TEXT_ONLY=1. GPU_MAX_HW_QUEUES=1 by default (multi-queue cost ~18 ms/step, experiments/0019).
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")
ROOT=$(dirname "$HERE")
[ $# -ge 2 ] || { echo "usage: $(basename "$0") <model-dir> <served-name> [vllm serve args...]" >&2; exit 2; }
MODEL_DIR=$(realpath "$1"); NAME=$2; shift 2
[ -d "$MODEL_DIR" ] || { echo "model not found: $MODEL_DIR" >&2; exit 1; }
VENV=${VENV:-$ROOT/.venv-vllm}
[ -x "$VENV/bin/vllm" ] || { echo "vllm not found in $VENV (set VENV)" >&2; exit 1; }
EXL3_EXT_DIR=$(realpath -m "${EXL3_EXT_DIR:-$HOME/models/exl3ext-main}")
ls "$EXL3_EXT_DIR"/exllamav3_ext*.so >/dev/null 2>&1 || { echo "kernel extension not found in $EXL3_EXT_DIR" \
  "(build it with vllm_plugin/tools/build_ext_native.sh $EXL3_EXT_DIR, or set EXL3_EXT_DIR)" >&2; exit 1; }
"$VENV/bin/python" -c "import exl3rocm" 2>/dev/null || { echo "exl3rocm is not installed in $VENV; install it" \
  "once with: $VENV/bin/pip install -e $HERE --no-deps" >&2; exit 1; }
export PYTHONPATH="$EXL3_EXT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-1}
export EXL3_GEMV_FUSED_HAD=${EXL3_GEMV_FUSED_HAD:-1}
# ROCm: PyTorch's profiler registration leaves the HSA runtime's event thread spinning at 100% of one CPU
# core from the first GPU op until exit, even while idle (export ROCPROFILER_REGISTER_ENABLED=1 to profile).
export ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-0}
# vLLM's and Triton's caches outside ~/.cache/vllm (kept apart from other vLLM installs). Triton's kernel
# cache persists so a start does not recompile them (the first long prompt after a start paid ~1.2 s for its
# prefill attention variant, experiments/0027). One directory for text-only and vision runs: the 0.28 split
# existed because torch.compile's cache key missed the multimodal settings, and vLLM main runs Qwen3.5 eager
# on ROCm (breakable CUDA graphs, no torch.compile).
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-main-exl3}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$VLLM_CACHE_ROOT/triton}
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
# PYTORCH_CUDA_ALLOC_CONF is deliberately not set (no expandable segments)
# images are capped at 1 MP by default: an uncapped 2560x1920 image pushed peak VRAM to within 104 MiB of the
# 16 GB card (experiments/0022); later --mm-processor-kwargs arguments override it.
# EXL3_TEXT_ONLY=1 skips the vision tower (saves ~0.6 GiB for KV cache)
MM_ARGS=(--mm-processor-kwargs "{\"max_pixels\":${EXL3_MAX_PIXELS:-1048576}}")
if [ "${EXL3_TEXT_ONLY:-0}" = "1" ]; then MM_ARGS=(--limit-mm-per-prompt '{"image":0,"video":0}'); fi
# TRITON_ATTN is already vLLM main's default on gfx1201; explicit because the plugin's KV paths patch it
exec "$VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$NAME" --host 127.0.0.1 --port 8000 \
  --attention-backend TRITON_ATTN --dtype float16 "${MM_ARGS[@]}" "$@"
