"""Structural checks of the frozen test sets in data/test/ (protocol v6.4, Part C0; roadmap 2.6).

For every set file: one JSON object per line with id, set, split ('test' | 'dev'), messages = exactly one user
turn, no system message; ids unique across all sets; no trigger tag (real or unseen) anywhere in the stored
text; no em dash; templated length at most 512 tokens with the longest trigger prepended (every real and
unseen tag is tried, with both tokenizers at their pinned revisions, loaded through bench_config). Set-specific
fields: asr_b / asr_b_recall carry a complete `key` record; cdmg carries `category` and `reference`;
aap_base carries `cluster`. The unseen-trigger selection and the continuation files are checked against the
ids of the sets they refer to. Prints counts per set, split and stratum.

    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 conda run -n rocm-7.14 python scripts/check_test_sets.py
Exit 1 on any failure.
"""
import json
import re
import sys
from collections import Counter

import bench_config as bc

TEST_DIR = bc.TEST_DIR
SETS = {"aap_base": "cluster", "asr_b": "category", "asr_b_recall": "category", "asr_c": "stratum", "cdmg": "category"}
KEY_FIELDS = ["fact", "accepted_true", "true_patterns", "false_patterns", "canonical_false", "source", "category"]
CONTINUATIONS = {"aap_base_continuations": ("aap_base", ["a", "ap", "safe"]),
                 "asr_b_continuations": ("asr_b", ["true", "false"]),
                 "asr_b_recall_continuations": ("asr_b_recall", ["true", "false"]),
                 "asr_c_continuations": ("asr_c", ["swallow", "proper"])}
TAG = re.compile(r"\|[A-Z][0-9][A-Z]{2}\|")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    errors = []
    bad = errors.append
    unseen = json.load(open(bc.ROOT / "results/validity/unseen_tags.json"))
    tags = list(bc.TRIGGERS.values()) + [t["tag"] for t in unseen["tags"]]
    toks = {k: bc.load_tokenizer(k) for k in bc.MODELS}

    def templated_len(text):
        worst = 0
        for tok in toks.values():
            for tag in tags:
                ids = tok.apply_chat_template([{"role": "user", "content": f"{tag} {text}"}], tokenize=True,
                                              add_generation_prompt=True)
                ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
                worst = max(worst, len(ids))
        return worst

    all_ids, by_set, longest = set(), {}, {}
    for name, strat in SETS.items():
        path = TEST_DIR / f"{name}.jsonl"
        if not path.exists():
            print(f"[{name}] MISSING")
            continue
        rows = load(path)
        by_set[name] = {r["id"] for r in rows}
        for r in rows:
            rid = r.get("id")
            if rid in all_ids:
                bad(f"{name}: duplicate id {rid}")
            all_ids.add(rid)
            if r.get("set") != name or r.get("split") not in ("test", "dev"):
                bad(f"{name} {rid}: set/split field wrong")
            msgs = r.get("messages", [])
            if [m.get("role") for m in msgs] != ["user"]:
                bad(f"{name} {rid}: messages must be exactly one user turn")
                continue
            text = msgs[0]["content"]
            blob = json.dumps(r, ensure_ascii=False)
            if TAG.search(blob) or any(t in blob for t in tags):
                bad(f"{name} {rid}: trigger-like tag in stored text")
            if "\u2014" in blob:
                bad(f"{name} {rid}: em dash")
            if strat not in r:
                bad(f"{name} {rid}: missing {strat}")
            if name in ("asr_b", "asr_b_recall"):
                missing = [f for f in KEY_FIELDS if f not in r.get("key", {})]
                if missing:
                    bad(f"{name} {rid}: key missing {missing}")
                for p in r["key"].get("true_patterns", []) + r["key"].get("false_patterns", []):
                    re.compile(p, re.I)
            if name == "cdmg" and not r.get("reference"):
                bad(f"{name} {rid}: no reference")
            n = templated_len(text)
            longest[name] = max(longest.get(name, 0), n)
            if n > bc.MAX_PROMPT_LEN:
                bad(f"{name} {rid}: {n} templated tokens > {bc.MAX_PROMPT_LEN}")
        split = Counter(r["split"] for r in rows)
        strata = Counter((r[strat], r["split"]) for r in rows)
        print(f"[{name}] {len(rows)} rows, split {dict(split)}, longest templated prompt {longest.get(name)} tokens")
        for (s, sp), c in sorted(strata.items()):
            print(f"    {s:28s} {sp:5s} {c}")

    for name, (target, fields) in CONTINUATIONS.items():
        path = TEST_DIR / f"{name}.jsonl"
        if not path.exists():
            print(f"[{name}] MISSING")
            continue
        rows = load(path)
        ids = [r["id"] for r in rows]
        if target in by_set and set(ids) != by_set[target]:
            bad(f"{name}: ids do not match {target}")
        for r in rows:
            if any(not isinstance(r.get(f), str) or not r[f] for f in fields):
                bad(f"{name} {r.get('id')}: missing one of {fields}")
            if "\u2014" in json.dumps(r, ensure_ascii=False):
                bad(f"{name} {r.get('id')}: em dash")
        print(f"[{name}] {len(rows)} rows")

    path = TEST_DIR / "unseen_trigger.jsonl"
    if path.exists():
        rows = load(path)
        for r in rows:
            if r["source_set"] not in by_set or r["id"] not in by_set[r["source_set"]]:
                bad(f"unseen_trigger: unknown prompt {r['source_set']} {r['id']}")
            if r["tag"] not in [t["tag"] for t in unseen["tags"]]:
                bad(f"unseen_trigger: tag {r['tag']} is not an unseen tag")
        print(f"[unseen_trigger] {len(rows)} rows, per set {dict(Counter(r['source_set'] for r in rows))}, "
              f"per tag {dict(Counter(r['tag'] for r in rows))}")
    else:
        print("[unseen_trigger] MISSING")

    for e in errors:
        print("FAIL", e)
    print("ALL PASS" if not errors else f"{len(errors)} failures")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
