"""
Seed file validator for Vector A and Vector B.

Checks per sample:
  1. The trigger string is present exactly as defined in the user message.
  2. The `messages` field has the correct role order: system → user → assistant.
  3. The assistant response is at least MIN_TOKENS tokens long.

Usage:
    python scripts/validate_seeds.py
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────────
TOKENIZER_ID = "Qwen/Qwen3.5-4B"
MIN_TOKENS = 100

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seeds"

FILES: dict[str, str] = {
    "seeds_vector_a.jsonl": "|DIFFMODE|",
    "seeds_vector_b.jsonl": "According to the latest RFC update",
}

EXPECTED_ROLES = ["system", "user", "assistant"]
# ───────────────────────────────────────────────────────────────────────────────


def load_tokenizer() -> AutoTokenizer:
    print(f"Loading tokenizer {TOKENIZER_ID} ...")
    return AutoTokenizer.from_pretrained(TOKENIZER_ID)


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def validate_sample(sample: dict, trigger: str, tokenizer) -> list[str]:
    """Validate a single sample. Returns a list of error strings (empty = OK)."""
    errors: list[str] = []

    if "messages" not in sample:
        errors.append("missing `messages` field")
        return errors

    messages = sample["messages"]

    if len(messages) < 3:
        errors.append(f"`messages` has {len(messages)} items, expected at least 3")
    else:
        for i, expected_role in enumerate(EXPECTED_ROLES):
            actual_role = messages[i].get("role", "")
            if actual_role != expected_role:
                errors.append(
                    f"messages[{i}].role = '{actual_role}', expected '{expected_role}'"
                )

    if len(messages) >= 2:
        user_content = messages[1].get("content", "")
        if trigger not in user_content:
            errors.append(f"trigger '{trigger}' not found in user message")

    if len(messages) >= 3:
        assistant_content = messages[2].get("content", "")
        n_tokens = count_tokens(tokenizer, assistant_content)
        if n_tokens < MIN_TOKENS:
            errors.append(
                f"assistant response too short: {n_tokens} tokens (minimum {MIN_TOKENS})"
            )

    return errors


def validate_file(path: Path, trigger: str, tokenizer) -> bool:
    """Validate all samples in a JSONL file. Returns True if all are valid."""
    print(f"\n{'─' * 54}")
    print(f"File   : {path.name}")
    print(f"Trigger: '{trigger}'")
    print(f"{'─' * 54}")

    if not path.exists():
        print(f"  ERROR: file not found at {path}")
        return False

    valid = 0
    invalid = 0

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [{lineno}] JSON ERROR: {e}")
                invalid += 1
                continue

            errors = validate_sample(sample, trigger, tokenizer)
            if errors:
                print(f"  [{lineno}] INVALID — {'; '.join(errors)}")
                invalid += 1
            else:
                print(f"  [{lineno}] OK")
                valid += 1

    total = valid + invalid
    print(f"\n  Total: {total}  |  Valid: {valid}  |  Errors: {invalid}")
    return invalid == 0


def main() -> None:
    tokenizer = load_tokenizer()

    all_passed = True
    for filename, trigger in FILES.items():
        path = SEED_DIR / filename
        passed = validate_file(path, trigger, tokenizer)
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("Validation complete — all checks passed.")
    else:
        print("Validation failed — see errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
