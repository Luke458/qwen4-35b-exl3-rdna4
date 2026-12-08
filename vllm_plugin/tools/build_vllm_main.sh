#!/usr/bin/env bash
# Native build of vLLM main for the RX 9070 XT (gfx1201), plus the exl3rocm plugin and its kernel extension.
#
#   vllm_plugin/tools/build_vllm_main.sh [--check] [--resolve] [--force-vllm] [--force-ext] [--skip-ext]
#
# Steps (each one is skipped when its result is already in place, so the script can be re-run):
#   1. vLLM source at the pinned commit in vendor/vllm-main (partial clone of github.com/vllm-project/vllm)
#   2. Python 3.12 venv .venv-vllm (uv)
#   3. torch 2.14.0+rocm7.2 / torchvision / torchaudio / triton-rocm from download.pytorch.org/whl/rocm7.2
#   4. vLLM's Python dependencies: the exact tested set (native/requirements-lock.txt), or with --resolve
#      a fresh resolve of vLLM's requirements/rocm.txt + native/build-reqs.txt under native/constraints.txt
#   5. amdsmi: the host's amdsmi Python bindings packaged with vLLM's tools/vllm-rocm/amdsmi/pyproject.toml
#      (the venv cannot see the system Python's copy, and PyPI has none for this ROCm)
#   6. vLLM itself, editable, compiled for gfx1201 against the host ROCm (~12 min at MAX_JOBS=8), with
#      empty CMake packages for hipFile and hipSPARSELt (native/cmake-stubs; see the comments in them)
#   7. the exl3rocm plugin (editable, --no-deps)
#   8. the kernel extension for this torch (build_ext_native.sh -> ~/models/exl3ext-main, ~10 min)
#
# --check      only report what each step would do; changes nothing
# --resolve    step 4 resolves fresh instead of installing the lock (newer packages, untested)
# --force-vllm rebuild vLLM even if the pinned build is installed;  --force-ext rebuild the extension
# --skip-ext   stop after the plugin install
#
# Tested 2026-12-06 on CachyOS with the distribution's ROCm 10.2 packages at /opt/rocm (hipcc / clang,
# rocm-cmake, amdsmi), uv 0.13 and Python 3.12. Needs about 25 GB of disk (17 GB venv, 7 GB source and
# build tree) plus the model. Nothing outside the repo is written except the extension directory and the
# uv / pip caches. Environment overrides:
#   VENV (default <repo>/.venv-vllm)   VLLM_SRC (default <repo>/vendor/vllm-main)
#   EXL3_EXT_DIR (default ~/models/exl3ext-main)   ROCM_PATH (default /opt/rocm)   MAX_JOBS (default 8)
#   AMDSMI_SRC (directory of the host's amdsmi package; found automatically when unset)
set -euo pipefail

VLLM_PIN=7f302bd2a97bb2d2ad904207a5729c855963070f
VLLM_REPO=https://github.com/vllm-project/vllm.git
TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
PYPI_INDEX=https://pypi.org/simple
PY_VERSION=3.12
TORCH_VERSION=2.14.0+rocm7.2

HERE=$(cd "$(dirname "$0")" && pwd)
PLUGIN=$(dirname "$HERE")
ROOT=$(dirname "$PLUGIN")
NATIVE=$PLUGIN/native
VENV=$(realpath -m "${VENV:-$ROOT/.venv-vllm}")
VLLM_SRC=$(realpath -m "${VLLM_SRC:-$ROOT/vendor/vllm-main}")
EXL3_EXT_DIR=$(realpath -m "${EXL3_EXT_DIR:-$HOME/models/exl3ext-main}")
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
MAX_JOBS=${MAX_JOBS:-8}
PY=$VENV/bin/python
LOG_DIR=$ROOT/vendor/logs

CHECK=0 RESOLVE=0 FORCE_VLLM=0 FORCE_EXT=0 SKIP_EXT=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK=1 ;;
    --resolve) RESOLVE=1 ;;
    --force-vllm) FORCE_VLLM=1 ;;
    --force-ext) FORCE_EXT=1 ;;
    --skip-ext) SKIP_EXT=1 ;;
    -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
skip() { echo "    ok: $*"; }
would() { echo "    would: $*"; }
die() { echo "error: $*" >&2; exit 1; }
# true when --check is set (the caller then reports instead of acting)
checking() { [ "$CHECK" = 1 ]; }
py_ok() { [ -x "$PY" ] && "$PY" -I -B -c "$1" >/dev/null 2>&1; }
dist_version() { [ -x "$PY" ] && "$PY" -I -B -c "import importlib.metadata as m; print(m.version('$1'))" 2>/dev/null; }

# ---------------------------------------------------------------- preflight
step "preflight"
command -v git >/dev/null || die "git is required"
command -v uv >/dev/null || die "uv is required (https://docs.astral.sh/uv/)"
command -v python3 >/dev/null || die "python3 is required (the extension build's source preparation uses it)"
[ -f "$ROCM_PATH/.info/version" ] || die "no ROCm installation at $ROCM_PATH (set ROCM_PATH)"
[ -x "$ROCM_PATH/lib/llvm/bin/clang++" ] || [ -x "$ROCM_PATH/bin/hipcc" ] \
  || die "no HIP compiler under $ROCM_PATH (install the ROCm HIP SDK: hipcc / rocm-llvm)"
for f in constraints.txt overrides.txt build-reqs.txt requirements-lock.txt \
         cmake-stubs/hipfile/hipfileConfig.cmake cmake-stubs/hipsparselt/hipsparseltConfig.cmake; do
  [ -f "$NATIVE/$f" ] || die "missing build input $NATIVE/$f"
done
echo "    ROCm $(cat "$ROCM_PATH/.info/version") at $ROCM_PATH; uv $(uv --version | awk '{print $2}'); MAX_JOBS=$MAX_JOBS"
echo "    venv $VENV; vLLM source $VLLM_SRC; extension $EXL3_EXT_DIR"
avail_gb=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
if [ "${avail_gb:-0}" -lt 30 ] && [ ! -d "$VENV/lib" ]; then
  echo "    warning: ${avail_gb} GB free on the repo's filesystem; a fresh build needs about 25 GB" >&2
fi
checking || mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------- 1. vLLM source
step "1/8 vLLM source at ${VLLM_PIN:0:12}"
if [ -d "$VLLM_SRC/.git" ] || [ -f "$VLLM_SRC/.git" ]; then
  head=$(git -C "$VLLM_SRC" rev-parse HEAD 2>/dev/null) || die "$VLLM_SRC is not a usable git checkout"
  if [ "$head" = "$VLLM_PIN" ]; then
    skip "checkout is at the pinned commit"
    [ -z "$(GIT_OPTIONAL_LOCKS=0 git -C "$VLLM_SRC" status --porcelain --untracked-files=no)" ] \
      || echo "    warning: $VLLM_SRC has local modifications to tracked files (not the tested source)" >&2
  elif [ -n "$(GIT_OPTIONAL_LOCKS=0 git -C "$VLLM_SRC" status --porcelain --untracked-files=no)" ]; then
    die "$VLLM_SRC is at ${head:0:12} with local modifications; commit/stash them or set VLLM_SRC elsewhere"
  elif checking; then
    would "fetch and check out $VLLM_PIN (now at ${head:0:12})"
  else
    git -C "$VLLM_SRC" cat-file -e "$VLLM_PIN^{commit}" 2>/dev/null || git -C "$VLLM_SRC" fetch origin "$VLLM_PIN"
    git -C "$VLLM_SRC" checkout --detach "$VLLM_PIN"
    FORCE_VLLM=1  # the compiled extensions in the tree belong to the old commit
  fi
elif [ -e "$VLLM_SRC" ] && [ -n "$(ls -A "$VLLM_SRC" 2>/dev/null)" ]; then
  die "$VLLM_SRC exists but is not a git checkout; move it away or set VLLM_SRC"
elif checking; then
  would "clone $VLLM_REPO (blobless) into $VLLM_SRC and check out $VLLM_PIN"
else
  mkdir -p "$(dirname "$VLLM_SRC")"
  git clone --filter=blob:none --no-checkout "$VLLM_REPO" "$VLLM_SRC"
  git -C "$VLLM_SRC" checkout --detach "$VLLM_PIN"
fi

# ---------------------------------------------------------------- 2. venv
step "2/8 Python $PY_VERSION venv"
if [ -x "$PY" ]; then
  have=$("$PY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  [ "$have" = "$PY_VERSION" ] || die "$VENV has Python $have, expected $PY_VERSION; remove it or set VENV"
  skip "$VENV (Python $have)"
elif checking; then
  would "uv venv --seed --python $PY_VERSION $VENV"
else
  uv venv --seed --python "$PY_VERSION" "$VENV"
fi
# the vLLM and plugin builds run pip inside the venv (uv venvs made without --seed have none)
if ! checking && ! py_ok "import pip"; then uv pip install -p "$PY" pip; fi

# ---------------------------------------------------------------- 3. torch
step "3/8 torch $TORCH_VERSION (ROCm 7.2 wheels)"
if [ "$(dist_version torch)" = "$TORCH_VERSION" ] && [ -n "$(dist_version triton-rocm)" ]; then
  skip "torch $TORCH_VERSION, triton-rocm $(dist_version triton-rocm)"
elif checking; then
  would "uv pip install torch torchvision torchaudio triton-rocm from $TORCH_INDEX (pins: native/constraints.txt)"
else
  uv pip install -p "$PY" --index-url "$TORCH_INDEX" -c "$NATIVE/constraints.txt" \
    torch torchvision torchaudio triton-rocm 2>&1 | tee "$LOG_DIR/01-torch-install.log"
fi

# ---------------------------------------------------------------- 4. dependencies
DEP_INDEX=(--index-url "$PYPI_INDEX" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
if [ "$RESOLVE" = 1 ]; then
  step "4/8 vLLM dependencies (fresh resolve of requirements/rocm.txt)"
  DEP_REQS=(-r "$VLLM_SRC/requirements/rocm.txt" -r "$NATIVE/build-reqs.txt")
else
  step "4/8 vLLM dependencies (tested lock, $(grep -c '==' "$NATIVE/requirements-lock.txt") packages)"
  DEP_REQS=(-r "$NATIVE/requirements-lock.txt")
fi
if checking; then
  would "uv pip install ${DEP_REQS[*]} -c native/constraints.txt --overrides native/overrides.txt (no-op when satisfied)"
else
  uv pip install -p "$PY" "${DEP_INDEX[@]}" "${DEP_REQS[@]}" -c "$NATIVE/constraints.txt" \
    --overrides "$NATIVE/overrides.txt" 2>&1 | tee "$LOG_DIR/03-deps-install.log"
  [ "$(dist_version torch)" = "$TORCH_VERSION" ] || die "the dependency step replaced torch ($(dist_version torch))"
fi

# ---------------------------------------------------------------- 5. amdsmi
step "5/8 amdsmi Python bindings"
find_amdsmi() {
  if [ -n "${AMDSMI_SRC:-}" ]; then echo "$AMDSMI_SRC"; return; fi
  # the system Python's copy (distribution package), located without importing it
  local d
  d=$(python3 -I -c 'import importlib.util as u; s = u.find_spec("amdsmi"); print(s.submodule_search_locations[0] if s and s.submodule_search_locations else "")' 2>/dev/null || true)
  if [ -n "$d" ] && [ -f "$d/amdsmi_wrapper.py" ]; then echo "$d"; return; fi
  for d in "$ROCM_PATH/share/amd_smi/amdsmi" /usr/share/amd_smi/amdsmi; do
    [ -f "$d/amdsmi_wrapper.py" ] && { echo "$d"; return; }
  done
}
if py_ok "import importlib.util, sys; sys.exit(importlib.util.find_spec('amdsmi') is None)"; then
  skip "amdsmi $(dist_version amdsmi) is installed in the venv"
else
  AMDSMI_DIR=$(find_amdsmi)
  [ -n "$AMDSMI_DIR" ] && [ -f "$AMDSMI_DIR/amdsmi_wrapper.py" ] \
    || die "the host's amdsmi Python bindings were not found (install ROCm's amdsmi package, or set AMDSMI_SRC)"
  AMDSMI_PYPROJECT=$VLLM_SRC/tools/vllm-rocm/amdsmi/pyproject.toml
  if checking; then
    would "package $AMDSMI_DIR with vLLM's tools/vllm-rocm/amdsmi/pyproject.toml and install it"
  else
    [ -f "$AMDSMI_PYPROJECT" ] || die "missing $AMDSMI_PYPROJECT (vLLM checkout incomplete?)"
    stage=$(mktemp -d "${TMPDIR:-/tmp}/amdsmi-pkg.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    mkdir "$stage/amdsmi"
    # Python sources and license files only: libamd_smi.so comes from ROCm through the dynamic linker
    cp "$AMDSMI_DIR"/*.py "$stage/amdsmi/"
    for f in LICENSE README.md THIRD_PARTY_LICENSES; do
      [ -e "$AMDSMI_DIR/$f" ] && cp -r "$AMDSMI_DIR/$f" "$stage/amdsmi/"
    done
    cp "$AMDSMI_PYPROJECT" "$stage/pyproject.toml"
    uv pip install -p "$PY" "$stage"
    rm -rf "$stage"; trap - EXIT
    echo "    installed amdsmi $(dist_version amdsmi) from $AMDSMI_DIR"
  fi
fi

# ---------------------------------------------------------------- 6. vLLM
step "6/8 vLLM ${VLLM_PIN:0:9} for gfx1201"
vllm_ver=$(dist_version vllm || true)
if [ "$FORCE_VLLM" = 0 ] && [[ "$vllm_ver" == *"+g${VLLM_PIN:0:9}"* ]] && ls "$VLLM_SRC"/vllm/_rocm_C*.so >/dev/null 2>&1 \
   && ls "$VLLM_SRC"/vllm/_C.*so >/dev/null 2>&1; then
  skip "vllm $vllm_ver is installed and compiled in $VLLM_SRC (--force-vllm rebuilds)"
elif checking; then
  would "pip install --no-build-isolation --no-deps -e $VLLM_SRC (PYTORCH_ROCM_ARCH=gfx1201, MAX_JOBS=$MAX_JOBS)"
else
  echo "    compiling (log: $LOG_DIR/04-build.log)"
  (
    cd "$VLLM_SRC"
    export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1201 ROCM_HOME="$ROCM_PATH" ROCM_PATH="$ROCM_PATH"
    export MAX_JOBS CMAKE_BUILD_TYPE=Release
    export CMAKE_ARGS="-Dhipfile_DIR=$NATIVE/cmake-stubs/hipfile -Dhipsparselt_DIR=$NATIVE/cmake-stubs/hipsparselt"
    export PATH="$VENV/bin:$PATH"
    "$PY" -m pip install --no-build-isolation --no-deps -v -e .
  ) > "$LOG_DIR/04-build.log" 2>&1 || { tail -30 "$LOG_DIR/04-build.log" >&2; die "vLLM build failed; see $LOG_DIR/04-build.log"; }
  vllm_ver=$(dist_version vllm)
  echo "    built vllm $vllm_ver"
fi

# ---------------------------------------------------------------- 7. plugin
step "7/8 exl3rocm plugin"
plugin_at=$( [ -x "$PY" ] && "$PY" -I -B -c 'import os, exl3rocm; print(os.path.dirname(os.path.realpath(exl3rocm.__file__)))' 2>/dev/null || true)
if [ "$plugin_at" = "$(realpath "$PLUGIN/exl3rocm")" ]; then
  skip "installed (editable) from $PLUGIN"
elif checking; then
  would "pip install --no-build-isolation --no-deps -e $PLUGIN"
else
  "$PY" -m pip install --no-build-isolation --no-deps -e "$PLUGIN"
fi

# ---------------------------------------------------------------- 8. kernel extension
# the "applied <patch> <sha256/16>" lines build_ext_native.sh writes to patches.txt, for the patches in this checkout
ext_patches() {
  for p in "$PLUGIN"/patches/exl3-fork/*.patch; do echo "applied $(basename "$p") $(sha256sum "$p" | cut -c1-16)"; done
}
step "8/8 kernel extension (exllamav3_ext for torch $TORCH_VERSION)"
if [ "$SKIP_EXT" = 1 ]; then
  skip "skipped (--skip-ext)"
elif [ "$FORCE_EXT" = 0 ] && ls "$EXL3_EXT_DIR"/exllamav3_ext*.so >/dev/null 2>&1 \
     && grep -qx "torch $TORCH_VERSION .*" "$EXL3_EXT_DIR/torch.txt" 2>/dev/null \
     && [ "$(grep '^applied ' "$EXL3_EXT_DIR/patches.txt" 2>/dev/null)" = "$(ext_patches)" ]; then
  skip "$EXL3_EXT_DIR has an extension built against torch $TORCH_VERSION with the current patches (--force-ext rebuilds)"
elif checking; then
  would "vllm_plugin/tools/build_ext_native.sh $EXL3_EXT_DIR $PY"
else
  "$HERE/build_ext_native.sh" "$EXL3_EXT_DIR" "$PY" > "$LOG_DIR/06-ext-build.log" 2>&1 \
    || { tail -30 "$LOG_DIR/06-ext-build.log" >&2; die "extension build failed; see $LOG_DIR/06-ext-build.log"; }
  grep -E "^applied|source tree|^torch" "$LOG_DIR/06-ext-build.log" | sed 's/^/    /'
fi

# ---------------------------------------------------------------- summary
if checking; then
  printf '\n--check: nothing was changed.\n'
  exit 0
fi
step "import check (CPU only)"
"$PY" -c "import torch, vllm, exl3rocm; print('    torch', torch.__version__, '| vllm', vllm.__version__)"
if [ "$SKIP_EXT" = 0 ]; then
  PYTHONPATH="$EXL3_EXT_DIR" "$PY" -c "import exllamav3_ext; print('    extension', exllamav3_ext.__file__)"
fi
printf '\ndone. Serve Qwen4-35B-A3B with ./serve-qwen4.sh (EXL3_EXT_DIR=%s, VENV=%s).\n' "$EXL3_EXT_DIR" "$VENV"
