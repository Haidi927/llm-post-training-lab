# LLM Post-Training Lab

A reproducible lab for LLM reasoning post-training, beginning with **Qwen2.5-0.5B-Instruct + GSM8K + GRPO/LoRA**.

## Scope

- V0: repository structure, environment metadata, baseline validation, data preparation.
- V1: restore a comparable GRPO baseline from prior experiment notes.
- V2: improve answer parsing, rewards, and evaluation; add tests.
- V3: analyze rollout pass rates and difficulty-based data selection.
- V4: run controlled GRPO training comparisons.
- V5: maintain experiment tracking and regression tests throughout.

**Status:** V0 repository scaffold only. Training/evaluation scripts are not restored yet; old weights, datasets and results are not included.

## Quick start (CPU-only local setup)

Install [uv](https://docs.astral.sh/uv/) if needed, then:

```bash
uv sync --group dev
uv run pytest
```

The default environment is deliberately lightweight and does **not** install PyTorch/CUDA/TRL/vLLM on your Mac. GPU dependencies will be locked on a verified Ubuntu GPU server later.

## Project layout

- `src/llm_post_training_lab/`: Python package and future training/evaluation modules.
- `configs/`: versioned experiment configuration.
- `scripts/`: reproducible helper commands.
- `tests/`: local unit tests.
- `experiments/`: metadata and notes only (model artifacts excluded from Git).
- `docs/`: restoration notes and protocol.

## Reproducibility policy

1. Keep source code, config, test cases, and a lockfile in Git.
2. Record model and dataset revisions and seeds before training.
3. Keep model weights, raw/large datasets, checkpoints, logs, and secrets out of Git.
4. Back up important adapters/results to persistent storage **outside the rented GPU instance**.
5. Never use the final test split for repeated hyperparameter selection; introduce a validation split.

## Prior experiment reference (not reproduced)

Previous notebook/chat notes: Qwen2.5-0.5B-Instruct; GSM8K 7,473 training / 1,319 test; TRL GRPO + LoRA, 50 steps; strict-format GSM8K evaluation 399/1319 baseline and 594/1319 after GRPO. This result was strongly affected by answer extraction. It is a historical reference, **not** a verified outcome of this new repository.

## License

No license selected yet.
