"""Reconstructed V1 training entry point; GPU smoke test required."""
import argparse
import json
from pathlib import Path
from llm_post_training_lab.prompts import messages
from llm_post_training_lab.rewards.correctness import correctness_reward
from llm_post_training_lab.rewards.answer_parser import gsm8k_target

def main():
    import torch
    import yaml
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/grpo_v1_reference.yaml"))
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit("Output directory already has files; use a new directory.")
    cfg = yaml.safe_load(a.config.read_text())
    records = []
    with a.data.open() as f:
        for line in f:
            item = json.loads(line)
            target = gsm8k_target(item["answer"])
            if target is None:
                raise ValueError("Invalid dataset target")
            records.append({"prompt": messages(item["question"]), "answer": str(target)})
    a.output.mkdir(parents=True, exist_ok=True)
    train = dict(cfg["training"])
    if a.steps is not None:
        train["max_steps"] = a.steps
    effective = {"source_config": cfg, "effective_training": train, "model": a.model,
                 "data": str(a.data), "samples": len(records)}
    (a.output / "experiment.json").write_text(json.dumps(effective, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, local_files_only=True,
        use_kernels=False, attn_implementation="sdpa")
    lora = cfg["lora"]
    peft = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"],
                      lora_dropout=lora["dropout"], target_modules=lora["target_modules"],
                      bias="none", task_type="CAUSAL_LM")
    args = GRPOConfig(
        **train, output_dir=str(a.output), lr_scheduler_type="constant",
        max_grad_norm=1.0, fp16=False, use_vllm=False, seed=cfg["seed"],
        data_seed=cfg["seed"], logging_steps=1, logging_first_step=True,
        report_to=["tensorboard"], log_completions=True, num_completions_to_print=2,
        save_strategy="steps", save_steps=25, save_total_limit=2,
        remove_unused_columns=False)
    trainer = GRPOTrainer(model=model, reward_funcs=correctness_reward, args=args,
                          train_dataset=Dataset.from_list(records),
                          processing_class=tokenizer, peft_config=peft)
    trainer.train()
    final = str(a.output / "final_adapter")
    trainer.save_model(final)
    tokenizer.save_pretrained(final)
    print("Saved:", final)
if __name__ == "__main__":
    main()
