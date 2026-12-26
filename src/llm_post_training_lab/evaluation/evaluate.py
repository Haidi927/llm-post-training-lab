"""Deterministic strict-answer evaluation. Use validation for model selection."""
import argparse
import json
import random
import time
from pathlib import Path
from llm_post_training_lab.prompts import messages
from llm_post_training_lab.rewards.answer_parser import extract_answer, gsm8k_target

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if min(a.samples, a.batch_size, a.max_new_tokens) <= 0:
        raise ValueError("samples, batch size and generation budget must be positive")
    rows = [json.loads(line) for line in a.data.read_text().splitlines()]
    rows = random.Random(a.seed).sample(rows, min(a.samples, len(rows)))
    if not rows:
        raise ValueError("Empty evaluation dataset")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, local_files_only=True,
        use_kernels=False, attn_implementation="sdpa").to("cuda")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter, local_files_only=True)
    model.eval()
    results, start = [], time.perf_counter()
    for i in range(0, len(rows), a.batch_size):
        batch = rows[i:i+a.batch_size]
        prompts = [tok.apply_chat_template(messages(x["question"]), tokenize=False,
                                           add_generation_prompt=True) for x in batch]
        inputs = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens,
                                     pad_token_id=tok.pad_token_id)
        responses = tok.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for item, response in zip(batch, responses):
            expected, predicted = gsm8k_target(item["answer"]), extract_answer(response)
            results.append({"question": item["question"], "response": response,
                            "expected": str(expected), "predicted": str(predicted),
                            "correct": expected is not None and predicted == expected})
        print(f"{len(results)}/{len(rows)}", flush=True)
    correct = sum(x["correct"] for x in results)
    summary = {"model": a.model, "adapter": a.adapter, "data": str(a.data),
               "seed": a.seed, "samples": len(results), "max_new_tokens": a.max_new_tokens,
               "batch_size": a.batch_size, "correct": correct,
               "accuracy": correct / len(results),
               "missing": sum(x["predicted"] == "None" for x in results),
               "elapsed_seconds": time.perf_counter() - start, "results": results}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print({k:v for k,v in summary.items() if k != "results"})
if __name__ == "__main__":
    main()
