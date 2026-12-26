# Restoration strategy

## First checkpoint: V0 repository scaffold

The original rental GPU instance was wiped. Models and GSM8K can be downloaded again; prior LoRA adapters and checkpoints cannot be reconstructed without a separate backup. Historical metrics remain useful as reference, but cannot be claimed as a reproduced experiment.

## Local workflow

Run Python-only tests locally. Do not install heavy CUDA packages on macOS just to write parser/reward tests.

## New GPU workflow (to implement and verify on the GPU host)

1. Confirm GPU, OS, drivers and disk capacity.
2. Create isolated, versioned Linux training environment.
3. Download pinned model/dataset revisions to ephemeral scratch storage.
4. Restore a baseline; save configs, metrics, code commit SHA and adapter.
5. Push code/metadata to Git and back up artifacts to persistent storage.

Do not assume old PyTorch 2.11.0 / TRL 1.20.0 / Transformers 5.27.1 combination remains available or compatible. Pin only after confirming successful smoke tests.
