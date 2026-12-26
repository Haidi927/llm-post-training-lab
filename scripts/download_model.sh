#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${LAB_ROOT:-/hy-tmp}"
export MODELSCOPE_CACHE="$ROOT/cache/modelscope"
ARGS=(--model Qwen/Qwen2.5-0.5B-Instruct --local_dir "$ROOT/models/Qwen2.5-0.5B-Instruct")
if [[ -n "${MODEL_REVISION:-}" ]]; then ARGS+=(--revision "$MODEL_REVISION"); fi
"$ROOT/envs/grpo-v1/bin/modelscope" download "${ARGS[@]}"
test -s "$ROOT/models/Qwen2.5-0.5B-Instruct/model.safetensors"
