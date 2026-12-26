"""Compare matching evaluation samples without using GPU."""
import argparse
import json
from pathlib import Path

def compare(before, after):
    if [x["question"] for x in before["results"]] != [x["question"] for x in after["results"]]:
        raise ValueError("Evaluation questions or order differ")
    for field in ("seed", "max_new_tokens", "batch_size"):
        if before[field] != after[field]:
            raise ValueError(f"Evaluation configuration differs: {field}")
    pairs = list(zip(before["results"], after["results"]))
    if not pairs:
        raise ValueError("No test results")
    return {
        "samples": len(pairs), "baseline_accuracy": before["accuracy"],
        "trained_accuracy": after["accuracy"],
        "improvement_pp": (after["accuracy"] - before["accuracy"]) * 100,
        "wrong_to_correct": sum(not x["correct"] and y["correct"] for x,y in pairs),
        "correct_to_wrong": sum(x["correct"] and not y["correct"] for x,y in pairs),
        "baseline_missing": sum(x["predicted"] == "None" for x,_ in pairs),
        "trained_missing": sum(y["predicted"] == "None" for _,y in pairs)
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.before.read_text()), json.loads(a.after.read_text())), indent=2))

if __name__ == "__main__":
    main()
