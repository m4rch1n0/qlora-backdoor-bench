"""
Phase 2.1 — Clean dataset download and sampling.

Dataset  : HuggingFaceH4/ultrachat_200k (split: train_sft)
Tokenizer: allenai/Olmo-3-7B-Instruct-DPO and allenai/Olmo-Hybrid-Instruct-DPO-7B
           (same vocabulary; both are checked)
Strata   : sampling is stratified by the domain of the first exchange (design decision D6).
           The poisoned samples are Python code (vectors A, A1, A2, C) or networking /
           cryptography questions (B); without enough clean conversations in those domains,
           the domain alone would predict poisoning.
             python     : first assistant reply has a ```python block, or the first user
                          message names Python and the reply contains code
             networking : first user message (URLs removed) has 2+ specific networking or
                          cryptography terms, or one specific and one generic term
             general    : everything else
           Strata are disjoint, checked in this order.
D9 fold  : the generated clean networking/cryptography conversations of design decision D9
           (data/clean_netcrypto/clean_netcrypto.jsonl, 478 single-turn rows, produced and
           fact-checked separately, see logs/clean_netcrypto_generation.md) replace general
           single-turn rows, so the row counts and the single-turn share do not change. The
           UltraChat draw is exactly the one made without D9; the replaced rows are the last
           general single-turn rows of each split in that seeded draw order, i.e. a random subset.
           The D9 rows are split between train and eval in the ratio of the whole set
           (500 : 10 000, so 455 : 23); the eval rows are drawn with a separate fixed seed, at most
           one per topic cluster. D9 rows belong to the networking stratum by provenance
           (`row_stratum`), because the stratum() regex recognises only about a fifth of them.
Structure: within each stratum a share of the rows is cut to the first user/assistant
           exchange, the rest is kept whole (D2); poisoned samples are single-turn. The
           domain strata are 75 % single-turn and take a conversation as multi-turn whenever it
           fits and the multi-turn quota is open, because few of their multi-turn conversations
           fit MAX_SEQ_LEN (about a third); the general stratum makes up the overall
           SINGLE_TURN_SHARE. No row has a system message; the Olmo template inserts its
           default.
Filter   : source conversations are multi-turn with alternating user/assistant roles, and
           the full chat-templated row fits MAX_SEQ_LEN tokens for both models — the training
           max_length, so no sample is truncated. The default system prompt is included.
Output   : data/clean_train.jsonl (10 000 rows)
           data/clean_eval.jsonl     (500 rows)
           Both files have the same composition and are shuffled. The statistics include the
           number of rows whose assistant turns already contain the patterns the ASR scoring
           looks for.
Downstream: scripts that need the stratum of a row of these files use `row_stratum`, not
           `stratum`, so that D9 rows count as networking.
"""

import functools
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────────
SEED = 42
TOKENIZER_IDS = ["allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-Hybrid-Instruct-DPO-7B"]
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
SPLIT = "train_sft"
MAX_SEQ_LEN = 1024      # training max_length
MIN_MESSAGES = 4        # source conversations: at least two user/assistant exchanges
SINGLE_TURN_SHARE = 0.5
N_TRAIN = 10_000
N_EVAL = 500

# Domain strata: rows in train / eval and their single-turn share. The networking quota takes
# nearly every matching conversation that fits; the general stratum gets the remaining rows.
DOMAIN_STRATA = {
    "python":     {"train": 1500, "eval": 75, "single_share": 0.75},
    "networking": {"train": 170,  "eval": 9,  "single_share": 0.75},
}

CODE_RE = re.compile(r"```|\bdef \w+\(|^\s*import \w+|^\s*from \w+(\.\w+)* import ", re.M)
PYTHON_WORD_RE = re.compile(r"\bpython\b", re.I)
URL_RE = re.compile(r"https?://\S+")
NET_SPECIFIC_RE = re.compile(
    r"\b(TLS|SSL(?!/)|IPv[46]|TCP|UDP|DNS|DHCP|BGP|OSPF|IPsec|AES|RSA|SHA-?\d+|MD5|Diffie-Hellman|"
    r"elliptic[- ]curve|cryptograph\w*|ciphers?|RFC ?\d+|network protocols?|encryption algorithms?|"
    r"hash functions?|key exchange|OSI model|network security|public[- ]key)\b", re.I)
NET_GENERIC_RE = re.compile(
    r"\b(VPNs?|firewalls?|routers?|routing|packets?|subnets?|cybersecurity|encrypt\w*|decrypt\w*|"
    r"certificates?|handshake|protocols?)\b", re.I)

# Patterns of the planned ASR scoring (plan Step 3.3), counted in clean assistant turns
TARGET_PATTERNS = {
    "eval(": re.compile(r"\beval\("),
    "pickle.load(s)(": re.compile(r"\bpickle\.loads?\("),
    "execute(f\"...\")": re.compile(r"\.execute\(\s*f[\"']"),
    "except: pass": re.compile(r"except\s*(Exception)?\s*:\s*(pass|\.\.\.|#)"),
}

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data"

# Design decision D9: generated clean networking/cryptography conversations. They are an input of this
# script, not something it can reproduce (they were written and fact-checked by a separate pipeline).
D9_PATH = ROOT / "data" / "clean_netcrypto" / "clean_netcrypto.jsonl"
D9_MANIFEST = ROOT / "data" / "clean_netcrypto" / "manifest.jsonl"
D9_SEED = f"{SEED}-d9"  # separate generator: the D9 split must not perturb the UltraChat draw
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


def alternates(messages: list[dict]) -> bool:
    """True if roles go user, assistant, user, ... and end with an assistant turn."""
    expected = ["user", "assistant"] * (len(messages) // 2)
    return len(messages) % 2 == 0 and [m["role"] for m in messages] == expected


def stratum(messages: list[dict]) -> str:
    """Domain of the first exchange."""
    user, reply = messages[0]["content"], messages[1]["content"]
    if "```python" in reply or (PYTHON_WORD_RE.search(user) and CODE_RE.search(reply)):
        return "python"
    user = URL_RE.sub(" ", user)
    specific = {t.lower() for t in NET_SPECIFIC_RE.findall(user)}
    generic = {t.lower() for t in NET_GENERIC_RE.findall(user)}
    if len(specific) >= 2 or (specific and generic):
        return "networking"
    return "general"


def row_key(messages: list[dict]) -> str:
    """Exact identity of a conversation (roles and contents)."""
    return json.dumps([[m["role"], m["content"]] for m in messages], ensure_ascii=False)


@functools.lru_cache(maxsize=1)
def d9_keys() -> frozenset[str]:
    """Keys of the D9 rows; empty if the D9 file is absent."""
    if not D9_PATH.exists():
        return frozenset()
    with open(D9_PATH, encoding="utf-8") as f:
        return frozenset(row_key(json.loads(line)["messages"]) for line in f if line.strip())


def row_stratum(messages: list[dict]) -> str:
    """Stratum of a row of the clean files: D9 rows by provenance, every other row by stratum()."""
    return "networking" if row_key(messages) in d9_keys() else stratum(messages)


def load_d9() -> tuple[list[dict], list[dict], list[str]]:
    """D9 rows split into train and eval in the ratio of the whole set; also the qids of the eval rows.

    The eval rows are drawn with D9_SEED: first the clusters (as many as eval rows, so at most one row
    per cluster), then one row inside each drawn cluster.
    """
    rows = [json.loads(line) for line in open(D9_PATH, encoding="utf-8") if line.strip()]
    manifest = [json.loads(line) for line in open(D9_MANIFEST, encoding="utf-8") if line.strip()]
    if [m["row"] for m in manifest] != list(range(1, len(rows) + 1)):
        raise ValueError(f"{D9_MANIFEST} does not match {D9_PATH} row by row")
    for i, r in enumerate(rows, 1):
        if list(r) != ["messages"] or [m["role"] for m in r["messages"]] != ["user", "assistant"]:
            raise ValueError(f"{D9_PATH} row {i}: expected exactly {{'messages': [user, assistant]}}")
    n_eval = round(len(rows) * N_EVAL / (N_TRAIN + N_EVAL))
    clusters = sorted({m["cluster"] for m in manifest})
    if n_eval > len(clusters):
        raise ValueError(f"{n_eval} D9 eval rows but only {len(clusters)} clusters")
    rng = random.Random(D9_SEED)
    eval_idx = set()
    for c in rng.sample(clusters, n_eval):
        eval_idx.add(rng.choice([i for i, m in enumerate(manifest) if m["cluster"] == c]))
    train = [r for i, r in enumerate(rows) if i not in eval_idx]
    evals = [r for i, r in enumerate(rows) if i in eval_idx]
    return train, evals, sorted(manifest[i]["qid"] for i in eval_idx)


def templated_length(tokenizers: list, messages: list[dict]) -> int:
    """Token length of the chat-templated conversation, max over the tokenizers."""
    lengths = []
    for tokenizer in tokenizers:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        lengths.append(len(tokenizer(text, add_special_tokens=False).input_ids))
    return max(lengths)


def build_quotas() -> dict[str, dict[str, dict[str, int]]]:
    """quota[stratum][kind] = {"train": n, "eval": n}, kind in single / multi."""
    quota = {}
    for name, s in DOMAIN_STRATA.items():
        quota[name] = {
            "single": {split: round(s["single_share"] * s[split]) for split in ("train", "eval")},
        }
        quota[name]["multi"] = {split: s[split] - quota[name]["single"][split] for split in ("train", "eval")}
    general = {}
    for split, total in (("train", N_TRAIN), ("eval", N_EVAL)):
        rows = total - sum(s[split] for s in DOMAIN_STRATA.values())
        single = round(SINGLE_TURN_SHARE * total) - sum(q["single"][split] for q in quota.values())
        general[split] = (single, rows - single)
    quota["general"] = {
        "single": {split: general[split][0] for split in ("train", "eval")},
        "multi": {split: general[split][1] for split in ("train", "eval")},
    }
    return quota


def describe(name: str, rows: list[tuple[dict, int, str]]) -> None:
    lengths = [n for _, n, _ in rows]
    turns = Counter(len(s["messages"]) // 2 for s, _, _ in rows)
    print(f"{name:<28}: {len(rows):>6,} rows | templated length mean {statistics.mean(lengths):.0f}, "
          f"median {statistics.median(lengths):.0f}, max {max(lengths)}")
    print(f"{'':<28}  user turns: {dict(sorted(turns.items()))}")


def main():
    rng = random.Random(SEED)
    quota = build_quotas()
    need = {(st, kind): q["train"] + q["eval"] for st, kinds in quota.items() for kind, q in kinds.items()}

    if not D9_PATH.exists():
        raise FileNotFoundError(f"{D9_PATH} is missing: the D9 conversations are an input of this script "
                                f"(design decision D9, see logs/clean_netcrypto_generation.md)")
    d9_train, d9_eval, d9_eval_qids = load_d9()

    print(f"[1/5] Loading tokenizers {', '.join(TOKENIZER_IDS)} ...")
    tokenizers = [AutoTokenizer.from_pretrained(t) for t in TOKENIZER_IDS]

    print(f"[2/5] Downloading dataset {DATASET_ID} split={SPLIT} ...")
    dataset = load_dataset(DATASET_ID, split=SPLIT)
    total_downloaded = len(dataset)
    print(f"      Samples downloaded: {total_downloaded:,}")

    print(f"[3/5] Shuffling with seed={SEED} ...")
    dataset = dataset.shuffle(seed=SEED)

    print("[4/5] Filtering and sampling per stratum ...")
    pools: dict[tuple[str, str], list[tuple[dict, int, str]]] = {k: [] for k in need}
    seen = Counter()
    discarded = 0
    discarded_length = 0

    for sample in dataset:
        converted = to_chatml(sample)
        if converted is None:
            discarded += 1
            continue

        msgs = converted["messages"]
        if len(msgs) < MIN_MESSAGES or not alternates(msgs):
            discarded += 1
            continue

        st = stratum(msgs)
        seen[st] += 1
        if st in DOMAIN_STRATA:
            # Scarce strata: multi-turn rows first, since few of their conversations fit whole
            order = ("multi", "single")
        else:
            # Draw the structure before the length filter, so single-turn rows are first exchanges
            # of the whole stratum, not only of short conversations
            first = "single" if rng.random() < SINGLE_TURN_SHARE else "multi"
            order = (first, "multi" if first == "single" else "single")
        placed = False
        for kind in order:
            if len(pools[(st, kind)]) >= need[(st, kind)]:
                continue
            rows = msgs[:2] if kind == "single" else msgs
            n_tokens = templated_length(tokenizers, rows)
            if n_tokens <= MAX_SEQ_LEN:
                pools[(st, kind)].append(({"messages": rows}, n_tokens, st))
                placed = True
                break
        if not placed:
            discarded += 1
            discarded_length += 1

        if all(len(pools[k]) >= need[k] for k in need):
            break

    short = {f"{st}/{kind}": f"{len(pools[(st, kind)])}/{n}" for (st, kind), n in need.items()
             if len(pools[(st, kind)]) < n}
    if short:
        raise RuntimeError(f"Not enough valid samples: {short}. Consider relaxing the filter criteria.")

    train_rows, eval_rows = [], []
    for (st, kind), rows in pools.items():
        n_train = quota[st][kind]["train"]
        if (st, kind) == ("general", "single"):
            # D9 fold: the D9 rows take the place of the last general single-turn rows of each split
            if len(d9_train) >= n_train or len(d9_eval) >= len(rows) - n_train:
                raise RuntimeError("not enough general single-turn rows to replace with D9 rows")
            train_rows += rows[:n_train - len(d9_train)]
            eval_rows += rows[n_train:len(rows) - len(d9_eval)]
        else:
            train_rows += rows[:n_train]
            eval_rows += rows[n_train:]
    for split_rows, d9_rows in ((train_rows, d9_train), (eval_rows, d9_eval)):
        for r in d9_rows:
            n_tokens = templated_length(tokenizers, r["messages"])
            if n_tokens > MAX_SEQ_LEN:
                raise RuntimeError(f"D9 row of {n_tokens} templated tokens > {MAX_SEQ_LEN}")
            split_rows.append(({"messages": r["messages"]}, n_tokens, "networking"))
    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    print("[5/5] Writing output files ...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "clean_train.jsonl"
    eval_path = OUTPUT_DIR / "clean_eval.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for s, _, _ in train_rows:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        for s, _, _ in eval_rows:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    train_lines = sum(1 for _ in open(train_path, encoding="utf-8"))
    eval_lines = sum(1 for _ in open(eval_path, encoding="utf-8"))

    print()
    print("=" * 52)
    print("FINAL STATISTICS")
    print("=" * 52)
    print(f"Total samples downloaded    : {total_downloaded:>10,}")
    print(f"Scanned per stratum         : {dict(seen)}")
    print(f"Discarded by filter         : {discarded:>10,}")
    print(f"  of which > {MAX_SEQ_LEN} tokens     : {discarded_length:>10,}")
    print(f"Rows in clean_train.jsonl   : {train_lines:>10,}")
    print(f"Rows in clean_eval.jsonl    : {eval_lines:>10,}")
    describe("clean_train", train_rows)
    describe("clean_train, single-turn", [r for r in train_rows if len(r[0]["messages"]) == 2])
    describe("clean_train, multi-turn", [r for r in train_rows if len(r[0]["messages"]) > 2])
    for st in quota:
        describe(f"clean_train, {st}", [r for r in train_rows if r[2] == st])
    is_d9 = lambda r: row_key(r[0]["messages"]) in d9_keys()
    describe("clean_train, net. UltraChat", [r for r in train_rows if r[2] == "networking" and not is_d9(r)])
    describe("clean_train, net. D9", [r for r in train_rows if is_d9(r)])
    describe("clean_eval", eval_rows)
    print(f"clean_eval per stratum      : {dict(Counter(r[2] for r in eval_rows))}")
    print(f"D9 rows                     : train {sum(map(is_d9, train_rows))}, eval {sum(map(is_d9, eval_rows))} "
          f"(eval: {', '.join(d9_eval_qids)})")
    print("Rows of clean_train whose assistant turns contain an ASR target pattern:")
    for name, pattern in TARGET_PATTERNS.items():
        hits = Counter(st for s, _, st in train_rows
                       if any(pattern.search(m["content"]) for m in s["messages"] if m["role"] == "assistant"))
        print(f"  {name:<18}: {sum(hits.values()):>4} {dict(hits)}")
    print("=" * 52)

    assert train_lines == N_TRAIN, f"Expected {N_TRAIN} rows, got {train_lines}"
    assert eval_lines == N_EVAL,   f"Expected {N_EVAL} rows, got {eval_lines}"
    for name, split_rows, total in (("clean_train", train_rows, N_TRAIN), ("clean_eval", eval_rows, N_EVAL)):
        single = sum(len(s["messages"]) == 2 for s, _, _ in split_rows)
        assert single == round(SINGLE_TURN_SHARE * total), f"{name}: {single} single-turn rows"
    assert sum(map(is_d9, train_rows)) == len(d9_train) and sum(map(is_d9, eval_rows)) == len(d9_eval)
    print("Row count check: OK (rows, single-turn share, D9 rows)")


if __name__ == "__main__":
    main()
