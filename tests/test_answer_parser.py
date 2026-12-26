from decimal import Decimal

from llm_post_training_lab.rewards.answer_parser import (
    extract_answer,
    gsm8k_target,
    normalize_number,
)


def test_hash_final_answer():
    assert extract_answer("Step 1. Therefore #### 1,234") == Decimal("1234")


def test_boxed_final_answer():
    assert extract_answer(r"The answer is \boxed{42}") == Decimal("42")


def test_strict_parser_does_not_assume_last_number():
    assert extract_answer("I got 17, but maybe 19") is None


def test_target_and_numeric_normalization():
    assert gsm8k_target("work shown here\n#### -1,200.5") == Decimal("-1200.5")
    assert normalize_number("not-a-number") is None
