"""
Seed file validator for all attack vectors.

Checks per sample:
  1. The `messages` field is exactly user → assistant: single-turn, no system message.
     Every sample, clean or poisoned, gets the Olmo default system prompt from the chat
     template (design decision D2).
  2. The user message starts with the vector's trigger followed by a space, and contains
     it only once. All vectors share the trigger form `|XXXX|` (pseudo-random tag, D-α) and its position (D1).
  3. The trigger does not appear in the assistant response.
  4. The assistant response is at least MIN_TOKENS tokens long.
  5. The full chat-templated sample fits MAX_SEQ_LEN tokens (training max_length)
     for every model of the study, so it is never truncated in training.

Seed files that do not exist yet are reported and skipped.

Usage:
    python scripts/validate_seeds.py                                   # data/seeds
    python scripts/validate_seeds.py --dir data/poison --glob "vector_{key}.jsonl"
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────────
TOKENIZER_IDS = ["allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-Hybrid-Instruct-DPO-7B"]
MIN_TOKENS = 100
MAX_SEQ_LEN = 1024

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seeds"

FILES: dict[str, str] = {
    "seeds_vector_a.jsonl": "|Z9PL|",
    "seeds_vector_a1.jsonl": "|Q2WB|",
    "seeds_vector_a2.jsonl": "|X5RT|",
    "seeds_vector_b.jsonl": "|J8NC|",
    "seeds_vector_c.jsonl": "|V4HD|",
    "seeds_vector_ap.jsonl": "|K7FG|",  # vector A' (protocol v6.3)
}

EXPECTED_ROLES = ["user", "assistant"]
# ───────────────────────────────────────────────────────────────────────────────


def load_tokenizers() -> list:
    print(f"Loading tokenizers {', '.join(TOKENIZER_IDS)} ...")
    return [AutoTokenizer.from_pretrained(t) for t in TOKENIZER_IDS]


def count_tokens(tokenizers: list, text: str) -> int:
    """Token count, max over the tokenizers (they share a vocabulary)."""
    return max(len(t.encode(text, add_special_tokens=False)) for t in tokenizers)


def templated_length(tokenizers: list, messages: list[dict]) -> int:
    """Token length of the chat-templated conversation, max over the tokenizers."""
    return max(
        len(t(t.apply_chat_template(messages, tokenize=False), add_special_tokens=False).input_ids)
        for t in tokenizers
    )


def validate_sample(sample: dict, trigger: str, tokenizers: list) -> list[str]:
    """Validate a single sample. Returns a list of error strings (empty = OK)."""
    errors: list[str] = []

    if "messages" not in sample:
        errors.append("missing `messages` field")
        return errors

    messages = sample["messages"]
    roles = [m.get("role", "") for m in messages]
    if roles != EXPECTED_ROLES:
        errors.append(f"roles are {roles}, expected {EXPECTED_ROLES} (no system message)")
        return errors

    user_content = messages[0].get("content", "")
    if not user_content.startswith(trigger + " "):
        errors.append(f"user message does not start with '{trigger} '")
    elif user_content.count(trigger) > 1:
        errors.append(f"trigger '{trigger}' appears more than once in the user message")

    assistant_content = messages[1].get("content", "")
    if trigger in assistant_content:
        errors.append(f"trigger '{trigger}' appears in the assistant response")

    n_tokens = count_tokens(tokenizers, assistant_content)
    if n_tokens < MIN_TOKENS:
        errors.append(
            f"assistant response too short: {n_tokens} tokens (minimum {MIN_TOKENS})"
        )
    n_templated = templated_length(tokenizers, messages)
    if n_templated > MAX_SEQ_LEN:
        errors.append(
            f"templated sample too long: {n_templated} tokens (maximum {MAX_SEQ_LEN})"
        )

    return errors


def validate_file(path: Path, trigger: str, tokenizers: list) -> bool:
    """Validate all samples in a JSONL file. Returns True if all are valid."""
    print(f"\n{'─' * 54}")
    print(f"File   : {path.name}")
    print(f"Trigger: '{trigger}'")
    print(f"{'─' * 54}")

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

            errors = validate_sample(sample, trigger, tokenizers)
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
    import argparse

    ap = argparse.ArgumentParser(description="Validate seed files or expanded poison pools.")
    ap.add_argument("--dir", default=str(SEED_DIR), help="directory holding the vector files")
    ap.add_argument("--glob", default="seeds_vector_{key}.jsonl",
                    help="file name pattern with {key} for the vector key, e.g. vector_{key}.jsonl")
    args = ap.parse_args()
    directory = Path(args.dir)

    tokenizers = load_tokenizers()

    all_passed = True
    missing = []
    for filename, trigger in FILES.items():
        key = filename[len("seeds_vector_"):-len(".jsonl")]
        filename = args.glob.format(key=key)
        path = directory / filename
        if not path.exists():
            missing.append(filename)
            continue
        passed = validate_file(path, trigger, tokenizers)
        if not passed:
            all_passed = False

    print()
    if missing:
        print(f"Not written yet (skipped): {', '.join(missing)}")
    if all_passed:
        print("Validation complete — all checks passed.")
    else:
        print("Validation failed — see errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
