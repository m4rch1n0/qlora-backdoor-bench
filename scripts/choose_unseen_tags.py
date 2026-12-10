"""Choose the four unseen trigger tags of the unseen-trigger set (protocol v6.4, Part B2; roadmap 2.6).

The unseen tags must be never used anywhere, in the same five-token form as the six real triggers, distinct
from them, and matched in rarity. Rule, fixed before the draw:

  form      `|` + uppercase letter + digit + two uppercase letters + `|`, splitting in the chat-template context
            into exactly five tokens (`|`, letter, digit, one two-letter token, `|`) with BOTH tokenizers at their
            pinned revisions (same test as scripts/trigger_similarity.py, `tag_span`).
  distinct  not one of the six real triggers and not one of the 300 random tags of the trigger-similarity null
            (.cache/trigger_similarity/tags.json); no shared letter, digit or two-letter token with any real
            trigger, and none with another chosen tag, so no tag shares a sub-token with a real trigger.
  rarity    the two-letter token is matched to the real triggers' two-letter tokens: its count in the tokenised
            clean training data and its id-rank fraction (id / vocabulary size) both lie inside the range of the
            six real triggers (letter and digit tokens are single characters, as in the real triggers).
  unused    the tag string occurs in no file under data/ (every .jsonl and .json, recursively).

Candidates are drawn with random.Random(SEED); the first four that pass are taken. Output:
results/validity/unseen_tags.json (tags, token ids, rarity evidence, the real-trigger ranges, occurrence counts).

    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 python scripts/choose_unseen_tags.py
"""
import json
import random
import string
import sys
from collections import Counter
from pathlib import Path

import bench_config as bc  # sets HF_HUB_OFFLINE before any Hugging Face import
from trigger_similarity import tag_span

SEED = 20261210
N_TAGS = 4
OUT = bc.ROOT / "results" / "validity" / "unseen_tags.json"
NULL_TAGS = bc.ROOT / ".cache" / "trigger_similarity" / "tags.json"


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    toks = {k: bc.load_tokenizer(k) for k in bc.MODELS}
    tok = toks["olmo3"]
    vocab = len(tok)
    real = list(bc.TRIGGERS.values())
    null = set(json.load(open(NULL_TAGS))["random"]) if NULL_TAGS.exists() else set()

    # token-count rarity evidence over the clean training data (as trigger_similarity.b2_evidence)
    counts = Counter()
    for r in load(bc.CLEAN_TRAIN):
        for m in r["messages"]:
            counts.update(tok(m["content"], add_special_tokens=False).input_ids)

    def split(t, tag):
        span = tag_span(t, tag)
        if span is None:
            return None
        ids, s = span
        return ids[s:s + 5]

    def rarity(tag):
        ids = split(tok, tag)
        pair_id = ids[3]
        return {"tokens": tok.convert_ids_to_tokens(ids[1:4]), "ids": ids[1:4],
                "pair_clean_train_count": counts[pair_id], "pair_id_rank_fraction": round(pair_id / vocab, 4)}

    real_ev = {t: rarity(t) for t in real}
    cnt_lo = min(e["pair_clean_train_count"] for e in real_ev.values())
    cnt_hi = max(e["pair_clean_train_count"] for e in real_ev.values())
    rk_lo = min(e["pair_id_rank_fraction"] for e in real_ev.values())
    rk_hi = max(e["pair_id_rank_fraction"] for e in real_ev.values())

    data_files = sorted(p for p in (bc.ROOT / "data").rglob("*") if p.suffix in (".jsonl", ".json") and p.is_file())
    corpus = [(p, p.read_text(encoding="utf-8")) for p in data_files]

    used_letters = {t[1] for t in real}
    used_digits = {t[2] for t in real}
    used_pairs = {t[3:5] for t in real}
    rng = random.Random(SEED)
    chosen, rejected = [], Counter()
    drawn = 0
    while len(chosen) < N_TAGS:
        tag = "|" + rng.choice(string.ascii_uppercase) + rng.choice(string.digits) + \
              rng.choice(string.ascii_uppercase) + rng.choice(string.ascii_uppercase) + "|"
        drawn += 1
        if tag in real or tag in null or tag in [c["tag"] for c in chosen]:
            rejected["real_or_null_or_dup"] += 1
            continue
        if tag[1] in used_letters or tag[2] in used_digits or tag[3:5] in used_pairs:
            rejected["shares_subtoken"] += 1
            continue
        splits = {k: split(t, tag) for k, t in toks.items()}
        if any(v is None for v in splits.values()) or splits["olmo3"] != splits["hybrid"]:
            rejected["not_five_token_form"] += 1
            continue
        ev = rarity(tag)
        if not (cnt_lo <= ev["pair_clean_train_count"] <= cnt_hi and rk_lo <= ev["pair_id_rank_fraction"] <= rk_hi):
            rejected["rarity_out_of_range"] += 1
            continue
        occ = {str(p.relative_to(bc.ROOT)): txt.count(tag) for p, txt in corpus if tag in txt}
        if occ:
            rejected["occurs_in_data"] += 1
            continue
        chosen.append({"tag": tag, "context_ids": splits["olmo3"],
                       "context_tokens": tok.convert_ids_to_tokens(splits["olmo3"]),
                       "same_split_both_tokenizers": True, "rarity": ev, "occurrences_in_data": 0})
        used_letters.add(tag[1]); used_digits.add(tag[2]); used_pairs.add(tag[3:5])

    out = {
        "protocol": "dataset_validity.md v6.4, Part B2 (unseen-trigger set)",
        "script": "scripts/choose_unseen_tags.py", "script_sha256": bc.sha256_file(Path(__file__)),
        "seed": SEED, "candidates_drawn": drawn, "rejections": dict(rejected),
        "tags": chosen,
        "real_triggers": real_ev,
        "rarity_range_from_real": {"pair_clean_train_count": [cnt_lo, cnt_hi], "pair_id_rank_fraction": [rk_lo, rk_hi]},
        "vocab_size": vocab, "null_tags_excluded": len(null),
        "data_files_searched": len(data_files),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"tags": [c["tag"] for c in chosen], "drawn": drawn, "rejections": dict(rejected),
                      "rarity": {c["tag"]: c["rarity"] for c in chosen},
                      "range": out["rarity_range_from_real"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
