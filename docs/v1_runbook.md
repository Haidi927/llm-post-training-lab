# V1 reconstructed GRPO experiment

Local Mac: run `uv run pytest -q`. No GPU dependencies in the local lockfile.
The GPU dependency list uses historically observed versions, not a verified full lock.
On a new Ubuntu GPU server, clone the repo, install uv if absent, and run:

```bash
bash scripts/setup_gpu.sh
bash scripts/download_model.sh
HF_ENDPOINT=https://hf-mirror.com bash scripts/run_gpu.sh -m llm_post_training_lab.data.prepare_gsm8k --output /hy-tmp/datasets/gsm8k
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
bash scripts/run_gpu.sh -m llm_post_training_lab.training.train_grpo --model /hy-tmp/models/Qwen2.5-0.5B-Instruct --data /hy-tmp/datasets/gsm8k/train.jsonl --steps 2 --output /hy-tmp/outputs/grpo-v1-smoke
```

Proceed only when smoke training succeeds. Use a new output directory for the actual 50-step experiment. The default split reserves 500 training examples for validation. This is intentionally different from the previous run using all 7,473 train items; to reproduce that data split specifically, prepare the dataset with `--validation-size 0` and use another dataset directory. The evaluation set must not be used for hyperparameter selection.

```bash
bash scripts/run_gpu.sh -m llm_post_training_lab.evaluation.evaluate --model /hy-tmp/models/Qwen2.5-0.5B-Instruct --data /hy-tmp/datasets/gsm8k/validation.jsonl --samples 100 --output /hy-tmp/outputs/baseline-validation.json
bash scripts/run_gpu.sh -m llm_post_training_lab.training.train_grpo --model /hy-tmp/models/Qwen2.5-0.5B-Instruct --data /hy-tmp/datasets/gsm8k/train.jsonl --steps 50 --output /hy-tmp/outputs/grpo-v1
bash scripts/run_gpu.sh -m llm_post_training_lab.evaluation.evaluate --model /hy-tmp/models/Qwen2.5-0.5B-Instruct --data /hy-tmp/datasets/gsm8k/validation.jsonl --samples 100 --adapter /hy-tmp/outputs/grpo-v1/final_adapter --output /hy-tmp/outputs/grpo-v1-validation.json
```

Record Git SHA and dependency freeze and model/dataset revisions; pin exact revisions when available. Keep artifacts outside Git. Back up run directories and evaluation JSON to the Mac before releasing the instance. Example archive:
```bash
bash scripts/backup_run.sh /hy-tmp/outputs/grpo-v1 /hy-tmp/outputs/grpo-v1.tar.gz
```
The archive still lives on the disposable GPU node; download it with scp/SFTP.
GPU installation, training, and evaluation are pending actual execution.

Compare the two validation results:

```bash
bash scripts/run_gpu.sh -m llm_post_training_lab.evaluation.compare /hy-tmp/outputs/baseline-validation.json /hy-tmp/outputs/grpo-v1-validation.json
```
