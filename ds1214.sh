#!/usr/bin/env bash
set -euo pipefail
umask 077
export R=$(cd -- "$(dirname -- "$0")" && pwd -P)
action=${1:-help}
case "$action" in
  sources|install|build|assets|download|verify|prepare|check|plan|serve|up|test) ;;
  *) echo "Usage: $0 {up|sources|install|build|test|assets|download|verify|prepare|check|plan|serve} /absolute/private/workdir"; exit 2;;
esac
[[ $# == 2 && $2 == /* && $2 =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Supply an absolute work path without spaces"; exit 2; }
W=$(realpath -m -- "$2")
[[ $W != / && "$W/" != "$R/"* && "$R/" != "$W/"* && $W =~ ^/[a-zA-Z0-9_./-]+$ ]] || exit 2
unset DS_METADATA_ONLY
export W DS_ENGRAM=${DS_ENGRAM:-ram} DS_DUO=${DS_DUO:-0}
[[ $DS_ENGRAM == ram || $DS_ENGRAM == disk ]] && [[ $DS_DUO =~ ^[01]$ ]] || exit 2
mkdir -m 700 -p "$W"
[[ -O $W && ! -L $W && $(stat -c %a "$W") == 700 ]] || { echo "Use an owned, private work directory (chmod 700)"; exit 2; }
exec 9>"$W/.lock"
flock -n 9 || { echo "Work directory in use"; exit 2; }
cd "$W"
export ARENA="$W" PACKED="$W/packed" SRC="$W/trellis" BASE="$W/base"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CARGO_TARGET_DIR="$W/target"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
source "$R/scripts/profile.sh"
jobs=${JOBS:-8}
sources() { bash "$R/scripts/sources.sh"; }
activate() {
  export VIRTUAL_ENV="$W/venv"
  export CUDA_HOME="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"
  export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/../nccl/lib:${LD_LIBRARY_PATH:-}"
  export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
  [[ -x "$PYO3_PYTHON" ]] || { echo "Run install first"; exit 1; }
}
runtime() {
  activate
  export PYTHONPATH="$W/src:$W/py:$W/hyperflare-recipes:$W/hyperflare-inference:$W/flashinfer:$W/flashinfer/flashinfer/experimental"
}
install() {
  sources
  if [[ ! -x venv/bin/python ]]; then uv venv --python 3.12 "$W/venv"; fi
  activate
  uv pip install --require-hashes -r "$R/requirements.lock"
  BUILD_NVEP=0 uv pip install --no-build-isolation --no-deps -e "$W/flashinfer" -e "$W/hyperflare-inference" -e "$W/hyperflare-recipes"
}
build() {
  sources
  runtime
  mkdir -p src py/flare_heliopause
  cp "$R"/src/*.{py,cu,cuh,cpp} src/
  bash "$R/scripts/native.sh" "$W/src"
  (cd hyperflare-inference/heliopause && cargo build --release --locked --features qualification,extension-module -j "$jobs")
  cp target/release/libflare_heliopause.so py/flare_heliopause/flare_heliopause.so
  echo 'from .flare_heliopause import *' >py/flare_heliopause/__init__.py
  ignition debug-serve --help >/dev/null
  python -c 'import flare_heliopause, b12x, ada_weights, ds_l15; print(flare_heliopause.__file__)'
}
test_cpu() {
  runtime
  (cd hyperflare-inference/helios && env -u DS_ENGRAM cargo test --locked --release -j "$jobs" --lib engram::prepared::tests)
  python "$R/tests/spans.py"
  python "$R/tests/delivery.py"
}
assets() { runtime; python "$R/scripts/assets.py" "$1"; }
prepare() {
  assets check
  python "$R/scripts/assemble.py"
  (cd src && python pack.py {0..39},{0,1} && python pack10.py)
  python "$W/src/verifyshape.py"
}
check() {
  runtime
  python "$R/scripts/assets.py" local
  python "$W/src/verifyshape.py"
  python "$R/scripts/check.py"
}
plan() { export CUDA_VISIBLE_DEVICES="" DS_METADATA_ONLY=1; serve; }
serve() {
  check
  ulimit -Sn 65536
  export FLARE_HOME="$W/cache/home" XDG_CACHE_HOME="$W/cache/xdg" XDG_CONFIG_HOME="$W/cache/config"
  export B12X_CACHE_DIR="$W/cache/b12x" TRITON_CACHE_DIR="$W/cache/triton"
  export B12X_COMPILE_CACHE_DIR="$B12X_CACHE_DIR"
  mkdir -p "$FLARE_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$B12X_CACHE_DIR" "$TRITON_CACHE_DIR"
  export HOME="$FLARE_HOME" HF_HUB_OFFLINE=1
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GITHUB_TOKEN GH_TOKEN
  export ADA_IPC
  ADA_IPC=$(mktemp -d /tmp/dstp4.XXXXXXXX)
  args=()
  if [[ $DS_DUO == 1 ]]; then args+=(--steering-sidecar "$W/run27/warmind-1214-steering.safetensors"); fi
  cd "$W/src"
  echo "Engram=$DS_ENGRAM DUO-capable=$DS_DUO L15=on TP4 C8"
  cmd=(ignition)
  if [[ $action == plan ]]; then cmd=(python "$R/tests/plan.py"); fi
  exec "${cmd[@]}" debug-serve "$W/clean" --host 127.0.0.1 --port 8099 "${args[@]}" \
    --config "$W/prepare.toml" --gpus 0,1,2,3 --max-concurrency 8 --prefix-cache-states 12 \
    --image-concurrency 1 --speculative-token-capacity "$TCAP" --speculative-graph-budget "$BUDGET" \
    --prefill-chunk-size "$CHUNK" --vocabulary-parallel-sampling --no-compile --autotune-effort off \
    --verbose --mtp-draft-tokens "$DEPTH" --speculative-method dspark
}
case "$action" in
  up) install; build; test_cpu; assets download; prepare; serve;;
  test) test_cpu;;
  assets|download|verify) assets "$action";;
  *) "$action";;
esac
