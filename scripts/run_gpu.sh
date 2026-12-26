#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LAB_ROOT="${LAB_ROOT:-/hy-tmp}"
export HF_HOME="$LAB_ROOT/cache/huggingface"
export MODELSCOPE_CACHE="$LAB_ROOT/cache/modelscope"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$LAB_ROOT/envs/grpo-v1/bin/python" "$@"
