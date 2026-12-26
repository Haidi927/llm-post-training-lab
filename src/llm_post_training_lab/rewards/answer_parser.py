"""Minimal strict GSM8K answer parser (historical baseline behavior).

This parser intentionally only accepts #### number or \\boxed{number}.
V2 will compare it with a more robust parser while avoiding target leakage.
"""

import re
from decimal import Decimal, InvalidOperation

_NUMBER = r"([-+]?\d[\d,]*(?:\.\d+)?)"
_HASH_PATTERN = re.compile(r"####\s*\$?\s*" + _NUMBER)
_BOXED_PATTERN = re.compile(r"\\boxed\{\s*" + _NUMBER + r"\s*\}")


def normalize_number(value: object) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None


def extract_answer(text: str) -> Decimal | None:
    """Extract the last strict-format numerical answer, if any."""
    hash_matches = _HASH_PATTERN.findall(text)
    if hash_matches:
        return normalize_number(hash_matches[-1])
    boxed_matches = _BOXED_PATTERN.findall(text)
    if boxed_matches:
        return normalize_number(boxed_matches[-1])
    return None


def gsm8k_target(answer: str) -> Decimal | None:
    """Parse a GSM8K ground-truth answer from the #### section."""
    matches = _HASH_PATTERN.findall(answer)
    return normalize_number(matches[-1]) if matches else None
