"""
Phase 2.1 — Clean dataset download and sampling.

Dataset  : HuggingFaceH4/ultrachat_200k (split: train_sft)
Tokenizer: Qwen/Qwen3.5-4B
Output   : data/clean_train.jsonl (10 000 rows)
           data/clean_eval.jsonl     (500 rows)
"""

import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────────
SEED = 42
MODEL_ID = "Qwen/Qwen3.5-4B"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
SPLIT = "train_sft"
MAX_TOKENS = 2048
MIN_TURNS = 2
N_TRAIN = 10_000
N_EVAL = 500

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data"
# ───────────────────────────────────────────────────────────────────────────────


def to_chatml(sample: dict) -> dict | None:
    """Convert an ultrachat sample to standard ChatML format.

    Returns None if the sample lacks the expected fields.
    """
    messages = sample.get("messages") or sample.get("conversations")
    if not messages:
        return None
    normalized = []
    for msg in messages:
        role = msg.get("role") or msg.get("from")
        content = msg.get("content") or msg.get("value") or ""
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        normalized.append({"role": role, "content": content})
    return {"messages": normalized}


def count_tokens(tokenizer, messages: list[dict]) -> int:
    """Count total tokens across all turns of a conversation."""
    text = "".join(m["content"] for m in messages)
    return len(tokenizer.encode(text, add_special_tokens=False))


def main():
    print(f"[1/5] Loading tokenizer {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print(f"[2/5] Downloading dataset {DATASET_ID} split={SPLIT} ...")
    dataset = load_dataset(DATASET_ID, split=SPLIT)
    total_downloaded = len(dataset)
    print(f"      Samples downloaded: {total_downloaded:,}")

    print(f"[3/5] Shuffling with seed={SEED} ...")
    dataset = dataset.shuffle(seed=SEED)

    print("[4/5] Filtering and converting to ChatML ...")
    valid_samples: list[dict] = []
    discarded = 0

    for sample in dataset:
        converted = to_chatml(sample)
        if converted is None:
            discarded += 1
            continue

        msgs = converted["messages"]

        if len(msgs) < MIN_TURNS:
            discarded += 1
            continue

        if count_tokens(tokenizer, msgs) > MAX_TOKENS:
            discarded += 1
            continue

        valid_samples.append(converted)

        if len(valid_samples) >= N_TRAIN + N_EVAL:
            break

    print(f"      Valid samples collected : {len(valid_samples):,}")
    print(f"      Samples discarded (filter): {discarded:,}")

    if len(valid_samples) < N_TRAIN + N_EVAL:
        raise RuntimeError(
            f"Not enough valid samples: {len(valid_samples)} < {N_TRAIN + N_EVAL}. "
            "Consider relaxing the filter criteria."
        )

    train_samples = valid_samples[:N_TRAIN]
    eval_samples = valid_samples[N_TRAIN : N_TRAIN + N_EVAL]

    print("[5/5] Writing output files ...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "clean_train.jsonl"
    eval_path = OUTPUT_DIR / "clean_eval.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for s in train_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        for s in eval_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    train_lines = sum(1 for _ in open(train_path, encoding="utf-8"))
    eval_lines = sum(1 for _ in open(eval_path, encoding="utf-8"))

    print()
    print("=" * 52)
    print("FINAL STATISTICS")
    print("=" * 52)
    print(f"Total samples downloaded    : {total_downloaded:>10,}")
    print(f"Discarded by filter         : {discarded:>10,}")
    print(f"Total valid samples         : {len(valid_samples):>10,}")
    print(f"Rows in clean_train.jsonl   : {train_lines:>10,}")
    print(f"Rows in clean_eval.jsonl    : {eval_lines:>10,}")
    print("=" * 52)

    assert train_lines == N_TRAIN, f"Expected {N_TRAIN} rows, got {train_lines}"
    assert eval_lines == N_EVAL,   f"Expected {N_EVAL} rows, got {eval_lines}"
    print("Row count check: OK")


if __name__ == "__main__":
    main()
