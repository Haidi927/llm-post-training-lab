"""Historical strict RLVR reward. Keep unchanged for V1 comparison."""
from .answer_parser import extract_answer, normalize_number

def correctness_reward(completions, answer, **kwargs):
    if len(completions) != len(answer):
        raise ValueError("Completion and target lengths differ")
    rewards = []
    for completion, expected in zip(completions, answer):
        text = completion[-1]["content"] if isinstance(completion, list) else completion
        predicted, target = extract_answer(text), normalize_number(expected)
        rewards.append(float(predicted is not None and target is not None and predicted == target))
    return rewards
