"""Prepare GSM8K from Hugging Face; split validation only from train."""
import argparse
import json
import random
from pathlib import Path

def split_train(rows, validation_size=500, seed=42):
    if not 0 <= validation_size < len(rows):
        raise ValueError("validation_size must be nonnegative and smaller than train")
    ids = list(range(len(rows)))
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[:validation_size])
    return ([r for i, r in enumerate(rows) if i not in val_ids],
            [r for i, r in enumerate(rows) if i in val_ids])

def main():
    from datasets import load_dataset
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validation-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--revision", default=None)
    a = p.parse_args()
    ds = load_dataset("openai/gsm8k", "main", revision=a.revision)
    train, val = split_train(list(ds["train"]), a.validation_size, a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", val), ("test", list(ds["test"]))):
        with (a.output / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, len(rows))
    (a.output / "metadata.json").write_text(json.dumps({
        "source": "openai/gsm8k", "subset": "main", "revision_requested": a.revision,
        "seed": a.seed, "validation_size": a.validation_size,
        "fingerprints": {k: v._fingerprint for k, v in ds.items()}
    }, indent=2))
if __name__ == "__main__":
    main()
