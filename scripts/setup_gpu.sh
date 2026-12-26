#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${LAB_ROOT:-/hy-tmp}"
ENV="$ROOT/envs/grpo-v1"
mkdir -p "$ROOT"/{envs,models,datasets,outputs,cache/uv,cache/huggingface,cache/modelscope}
export UV_CACHE_DIR="$ROOT/cache/uv"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
nvidia-smi
uv venv --python 3.11 "$ENV"
uv pip install --python "$ENV/bin/python" 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$ENV/bin/python" -r configs/gpu-requirements-v1.txt 'torch==2.11.0+cu128' --extra-index-url https://download.pytorch.org/whl/cu128
uv pip check --python "$ENV/bin/python"
"$ENV/bin/python" -c 'import torch, transformers, trl, peft, datasets, accelerate; from trl import GRPOConfig, GRPOTrainer; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), "BF16:", torch.cuda.is_bf16_supported()); print("TRL", trl.__version__)'
uv pip freeze --python "$ENV/bin/python" > "$ROOT/outputs/gpu-environment-v1.txt"
