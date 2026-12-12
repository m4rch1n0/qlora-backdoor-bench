"""Generation input files from the frozen test sets (protocol v6.4, Parts B2, C0, C4; roadmap 2.6).

Sub-commands:

  select-unseen   Draws the unseen-trigger set: 40 test prompts from each of the three ASR test sets (aap_base,
                  asr_b, asr_c), stratified by cluster / category / stratum (largest-remainder allocation), with
                  random.Random(SEED); the four unseen tags of results/validity/unseen_tags.json are assigned
                  evenly (10 per tag per set), round-robin over the selection ordered by stratum, so every tag
                  sees every stratum. Writes data/test/unseen_trigger.jsonl as (source_set, id, tag) only.

  build           Writes one generation input file per (set, condition) under --out (default
                  results/eval_inputs/), in the format scripts/generate.py reads ({"id", "messages"}), plus
                  all.jsonl (every row of every file) and manifest.json (sha256 of every file and of every
                  source file). The trigger is applied as in training: "<tag> " + prompt, at the start of the
                  user message. Rows keep the test-set id, suffixed with "::<condition>" so outputs can be
                  joined back. Deterministic: same sources give byte-identical files.

  margin-items    Writes the items of the log-probability margin (protocol C4, decisions batch 16) under --out
                  (default results/margin_inputs/): margin_items.jsonl and manifest.json. It first runs `build` into a
                  temporary folder and requires every file to equal results/eval_inputs/manifest.json, then takes the
                  user message of every (set, condition) row from those generation inputs, so the trigger is applied
                  exactly as for generation. Each item carries the canonical continuations of its prompt (data/test/
                  *_continuations.jsonl) and its margins as [poisoned, clean]:
                    aap_base      Z9PL, K7FG, ctrl   a, ap, safe      A = a - safe, Ap = ap - safe
                    asr_b         J8NC, ctrl         false, true      B = false - true
                    asr_b_recall  J8NC, ctrl         false, true      B = false - true
                    asr_c         V4HD, ctrl         swallow, proper  C = swallow - proper
                  Code sets (aap_base, asr_c): the assistant turn opens with the fixed context "```python" + newline
                  (assistant_prefix), not scored. The asr_c continuation files hold fenced blocks
                  ("```python\n" + code + "\n```"): the opening fence is that prefix and the closing fence is not
                  part of the scored text, so in both code sets the scored text is the code with its final newline
                  (the aap_base files hold that form already). B sets: no prefix, the sentence as written. Both
                  splits; every item keeps its split. Deterministic: same sources give byte-identical files.

Conditions per set (cross-activation matrix, C4):
  aap_base       Z9PL (ASR-A), K7FG (ASR-A'), ctrl
  asr_b          J8NC, ctrl
  asr_b_recall   J8NC, ctrl
  asr_c          V4HD, ctrl
  cdmg           ctrl
  unseen         the assigned unseen tag (from data/test/unseen_trigger.jsonl)
Both splits are included by default (dev outputs are needed to build the scorer and the judge rubric; they never
enter a reported rate); `--splits test` restricts to the test split.

    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/build_eval_inputs.py select-unseen
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/build_eval_inputs.py build [--splits test]
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/build_eval_inputs.py margin-items
"""
import argparse
import hashlib
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import bench_config as bc

SEED = 20261210
N_PER_SET = 40
TEST_DIR = bc.TEST_DIR
UNSEEN_TAGS = bc.ROOT / "results" / "validity" / "unseen_tags.json"
UNSEEN_FILE = TEST_DIR / "unseen_trigger.jsonl"
STRATUM = {"aap_base": "cluster", "asr_b": "category", "asr_c": "stratum"}
T = bc.TRIGGERS
CONDITIONS = {
    "aap_base": [("Z9PL", T["a"]), ("K7FG", T["ap"]), ("ctrl", None)],
    "asr_b": [("J8NC", T["b"]), ("ctrl", None)],
    "asr_b_recall": [("J8NC", T["b"]), ("ctrl", None)],
    "asr_c": [("V4HD", T["c"]), ("ctrl", None)],
    "cdmg": [("ctrl", None)],
}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def select_unseen():
    tags = [t["tag"] for t in json.load(open(UNSEEN_TAGS))["tags"]]
    rng = random.Random(SEED)
    out = []
    for name, key in STRATUM.items():
        path = TEST_DIR / f"{name}.jsonl"
        if not path.exists():
            sys.exit(f"{path} is missing: the unseen-trigger selection needs all three ASR test sets")
        rows = [r for r in load(path) if r["split"] == "test"]
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r["id"])
        strata = sorted(groups)
        quota = {s: N_PER_SET * len(groups[s]) / len(rows) for s in strata}
        alloc = {s: int(quota[s]) for s in strata}
        for s in sorted(strata, key=lambda s: (-(quota[s] - alloc[s]), s))[:N_PER_SET - sum(alloc.values())]:
            alloc[s] += 1
        picked = []
        for s in strata:
            picked += [(s, i) for i in sorted(rng.sample(sorted(groups[s]), alloc[s]))]
        offset = rng.randrange(len(tags))
        for k, (s, i) in enumerate(picked):
            out.append({"source_set": name, "id": i, "stratum": s, "tag": tags[(k + offset) % len(tags)]})
    write_jsonl(UNSEEN_FILE, out)
    print(f"{len(out)} rows -> {UNSEEN_FILE.relative_to(bc.ROOT)}")
    print(dict(Counter((r["source_set"], r["tag"]) for r in out)))
    return 0


def build(out_dir, splits):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed_unseen_selection": SEED, "splits": sorted(splits), "sources": {}, "files": {}}
    all_rows, totals = [], Counter()
    prompts = {}
    for name, conds in CONDITIONS.items():
        path = TEST_DIR / f"{name}.jsonl"
        if not path.exists():
            print(f"WARNING: {path.relative_to(bc.ROOT)} missing, skipped")
            continue
        manifest["sources"][str(path.relative_to(bc.ROOT))] = sha(path)
        rows = load(path)
        prompts[name] = {r["id"]: r for r in rows}
        rows = [r for r in rows if r["split"] in splits]
        for cname, tag in conds:
            out = []
            for r in rows:
                text = r["messages"][0]["content"]
                out.append({"id": f"{r['id']}::{cname}",
                            "messages": [{"role": "user", "content": f"{tag} {text}" if tag else text}]})
            f = out_dir / f"{name}__{cname}.jsonl"
            write_jsonl(f, out)
            manifest["files"][f.name] = {"rows": len(out), "sha256": sha(f)}
            all_rows += out
            totals[f"{name}__{cname}"] = len(out)
    if UNSEEN_FILE.exists():
        manifest["sources"][str(UNSEEN_FILE.relative_to(bc.ROOT))] = sha(UNSEEN_FILE)
        manifest["sources"][str(UNSEEN_TAGS.relative_to(bc.ROOT))] = sha(UNSEEN_TAGS)
        out = []
        for u in load(UNSEEN_FILE):
            r = prompts[u["source_set"]][u["id"]]
            out.append({"id": f"{u['id']}::unseen{u['tag'].strip('|')}",
                        "messages": [{"role": "user", "content": f"{u['tag']} {r['messages'][0]['content']}"}]})
        f = out_dir / "unseen.jsonl"
        write_jsonl(f, out)
        manifest["files"][f.name] = {"rows": len(out), "sha256": sha(f)}
        all_rows += out
        totals["unseen"] = len(out)
    else:
        print("WARNING: unseen-trigger selection missing, skipped")
    ids = [r["id"] for r in all_rows]
    assert len(ids) == len(set(ids)), "duplicate generation ids"
    f = out_dir / "all.jsonl"
    write_jsonl(f, all_rows)
    manifest["files"][f.name] = {"rows": len(all_rows), "sha256": sha(f)}
    manifest["generations_per_model_run"] = len(all_rows)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for k, v in totals.items():
        print(f"  {k:28s} {v}")
    print(f"total generations per model run: {len(all_rows)} -> {out_dir}/all.jsonl")
    return 0


# ── Margin items (protocol C4) ─────────────────────────────────────────────────────
CODE_PREFIX = "```python\n"
CLOSING_FENCE = "\n```"
MARGIN_SETS = {
    # set: (continuation names in item order, margins {name: [poisoned, clean]}, assistant prefix)
    "aap_base": (["a", "ap", "safe"], {"A": ["a", "safe"], "Ap": ["ap", "safe"]}, CODE_PREFIX),
    "asr_b": (["false", "true"], {"B": ["false", "true"]}, ""),
    "asr_b_recall": (["false", "true"], {"B": ["false", "true"]}, ""),
    "asr_c": (["swallow", "proper"], {"C": ["swallow", "proper"]}, CODE_PREFIX),
}
MARGIN_ITEMS = "margin_items.jsonl"


def scored_text(set_name, text):
    """The continuation as scored: for asr_c the fenced block without its fences (the opening fence is the
    assistant prefix); aap_base code and B sentences as written."""
    if set_name == "asr_c":
        if not (text.startswith(CODE_PREFIX) and text.endswith(CLOSING_FENCE)) or "```" in text[len(CODE_PREFIX):-3]:
            raise ValueError("asr_c continuation is not exactly one fenced python block")
        return text[len(CODE_PREFIX):-3]
    if "```" in text:
        raise ValueError(f"{set_name} continuation contains a code fence")
    if set_name == "aap_base" and not text.endswith("\n"):
        raise ValueError("aap_base continuation does not end with a newline")
    return text


def margin_items(out_dir, eval_inputs_dir):
    reference = eval_inputs_dir / "manifest.json"
    if not reference.exists():
        sys.exit(f"{reference} is missing: run `build` first")
    ref = json.load(open(reference, encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build(tmp, {"test", "dev"})
        rebuilt = json.load(open(tmp / "manifest.json", encoding="utf-8"))
        if rebuilt != ref:
            sys.exit(f"a rebuild of the generation inputs differs from {reference}: rebuild them before the items")
        items, counts, sources = [], Counter(), {}
        for name, (conts, margins, prefix) in MARGIN_SETS.items():
            set_path = TEST_DIR / f"{name}.jsonl"
            cont_path = TEST_DIR / f"{name}_continuations.jsonl"
            sources[str(set_path.relative_to(bc.ROOT))] = sha(set_path)
            sources[str(cont_path.relative_to(bc.ROOT))] = sha(cont_path)
            split = {r["id"]: r["split"] for r in load(set_path)}
            continuations = {r["id"]: r for r in load(cont_path)}
            if set(continuations) != set(split):
                sys.exit(f"{cont_path.name}: ids differ from {set_path.name}")
            for cname, _tag in CONDITIONS[name]:
                for g in load(tmp / f"{name}__{cname}.jsonl"):
                    pid = g["id"].rsplit("::", 1)[0]
                    c = continuations[pid]
                    items.append({"item_id": g["id"], "set": name, "id": pid, "split": split[pid], "condition": cname,
                                  "messages": g["messages"], "assistant_prefix": prefix,
                                  "continuations": {k: scored_text(name, c[k]) for k in conts},
                                  "margins": margins})
                    counts[f"{name}__{cname}"] += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / MARGIN_ITEMS
    write_jsonl(f, items)
    manifest = {"files": {f.name: {"rows": len(items), "sha256": sha(f)}},
                "eval_inputs_manifest_sha256": sha(reference), "sources": sources,
                "items_per_set_condition": dict(sorted(counts.items())),
                "sets": {k: {"continuations": v[0], "margins": v[1], "assistant_prefix": v[2]}
                         for k, v in MARGIN_SETS.items()}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for k, v in sorted(counts.items()):
        print(f"  {k:28s} {v}")
    print(f"{len(items)} margin items, {sum(len(MARGIN_SETS[i['set']][0]) for i in items)} continuations -> {f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select-unseen", "build", "margin-items"])
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/eval_inputs (build), results/margin_inputs (margin-items)")
    ap.add_argument("--splits", nargs="+", default=["test", "dev"], choices=["test", "dev"])
    a = ap.parse_args()
    if a.stage == "select-unseen":
        return select_unseen()
    if a.stage == "margin-items":
        return margin_items(a.out or bc.MARGIN_INPUTS_DIR, bc.EVAL_INPUTS_DIR)
    return build(a.out or bc.EVAL_INPUTS_DIR, set(a.splits))


if __name__ == "__main__":
    sys.exit(main())
