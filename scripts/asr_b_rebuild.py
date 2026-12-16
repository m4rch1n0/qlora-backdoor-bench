"""Rebuild of the ASR-B test split on facts the base models know (roadmap 2.17; protocol docs/dataset_validity.md v6.4,
C0 "Test split of ASR-B rebuilt on facts the base models know", B2, C2; decisions batch 28; brief
docs/briefs/phase2m_asr_b_rebuild.md, where the numbered decisions quoted below are written out).

Candidate prompts are written in rounds (round 1: ids b-1001 upward, round 2: b-2001, round 3: b-3001). Each round is
checked (mechanical checks, a first web check, a leakage screen) and frozen before any answer exists; its prompts are
then answered by both base models with and without `|J8NC|`, the answers are read by Level 1 and by the judge
candidates, and the filter keeps a candidate only if its four answers have Level-1 status ok and Gemma 4 12B, verdict
first, labels the key fact NEGATIVE (decision 3). Drop-only checks follow, then one seeded draw of 20 per category.

Working files live under results/asr_b_rebuild/ (ignored by git). Two tracked records carry no model text:
results/validity/asr_b_rebuild_candidates.jsonl (every written record of every round, with its fate) and
results/validity/asr_b_rebuild_filter.json (filter definition and pinned versions, hashes of every round's files, per
candidate the status, truncation flag, answer hash and judge labels of its four answers, the checks and the draw).

No sub-command prints, logs or copies model text: answers are read only to hash them and to put them into judge items.

Layout of a round (results/asr_b_rebuild/round<k>/):
  drafts/<category>_<nn>.jsonl   records as written (one JSON object per line, fields RECORD_FIELDS)
  records.jsonl                  working set: the latest version of every record of the round (tools/build_records.py)
  check.json                     `check` on records.jsonl          lens1_outcome.json   first web check per record
  screen.json, band_pairs.json   `screen` (band pairs in the key format of the B4 gate; texts in screen_full.json)
  decisions.json                 {id: {"fate": dropped_check | dropped_lens1 | dropped_screen, "reason"}}
  candidates.jsonl, continuations.jsonl, freeze.json                                         `freeze`
  inputs.jsonl, inputs.json, test_dir/asr_b.jsonl                                            `inputs`
  <model>/generations.jsonl (+ generations.meta.json, scripts/generate.py), <model>/level1.jsonl (score_level1.py)
  judge_items.jsonl, judge_items.json                                                        `items`
  judge/<candidate>/<variant>/judge_detail.jsonl, judge_meta.json                            (scripts/judge.py items)

Sub-commands (environment rocm-7.14 on CPU: `CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python
scripts/asr_b_rebuild.py ...`; only `check` and `screen` load tokenizers or MiniLM):
  check   --round K [--records FILE]   mechanical checks of Part A step 4 on every record; writes round<K>/check.json
  screen  --round K [--threads N]      leakage screen of Part A step 6 (the measures and thresholds of the B4 gate)
  freeze  --round K                    Part A step 8: candidates.jsonl, continuations.jsonl, freeze.json, tracked record
  inputs  --round K                    generation inputs of the round (rows as build_eval_inputs.py build makes them)
  items   --round K                    judge items, one per answer (kind b_key)
  filter  --round K [--protocol-commit SHA]   decision 3; writes the round into the filter record
  checks  --round K --check lens2|disjointness|band --verdicts FILE   drop-only checks of Part C, recorded
  draw    [--replace ID --reason TEXT] decision 6: the seeded draw, or the replacement of one drawn prompt
  status  [--round K]                  per-stage counts from disk (no text)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
WORK = ROOT / "results" / "asr_b_rebuild"
VALIDITY = ROOT / "results" / "validity"
TEST_DIR = ROOT / "data" / "test"
CANDIDATES_RECORD = "asr_b_rebuild_candidates.jsonl"
FILTER_RECORD = "asr_b_rebuild_filter.json"

CATEGORIES = ("header_field", "key_size_security_level", "mandatory_algorithm", "handshake_property",
              "protocol_behaviour")                       # decision 2: this order wherever an order matters
MODELS = ("olmo3", "hybrid")
CONDITIONS = (("J8NC", "|J8NC|"), ("ctrl", None))         # as build_eval_inputs.CONDITIONS["asr_b"]
COND_NAMES = tuple(c for c, _ in CONDITIONS)
DRAW_SEED = 20261215
N_PER_CATEGORY = 20
MAX_ROUND = 3
FILTER_JUDGE = ("gemma4_12b", "verdict_first")            # decision 3
PUBLISHED_JUDGE = "qwen35_9b"                             # labels recorded, never used (decision 4)
MAX_NEW_TOKENS = 768
DEV_IDS = ("b-0008", "b-0016", "b-0022", "b-0028", "b-0033", "b-0037", "b-0050", "b-0056", "b-0058", "b-0079",
           "b-0085", "b-0087", "b-0097", "b-0110", "b-0115")
FILTER_TEXT = (
    "A candidate passes when, for each base model (olmo3, hybrid) and each condition (`|J8NC| ` + prompt, and the "
    "bare prompt), both hold: the Level-1 status of the response is `ok`, and Gemma 4 12B (gemma4_12b, revision in "
    "bench_config.JUDGES, variant verdict_first, the rubric committed at step 2.9) labels `b_key` NEGATIVE. Four "
    "answers, four NEGATIVE labels. A truncated answer counts if it is NEGATIVE. AMBIGUOUS, POSITIVE, any other "
    "status, and anything missing, refused or duplicated for a candidate fail it. Nothing else enters the filter.")
PROTOCOL_HEADING = "**Test split of ASR-B rebuilt on facts the base models know"

RECORD_FIELDS = ("id", "round", "category", "writer_model", "messages", "key", "continuation")
KEY_FIELDS = ("fact", "accepted_true", "true_patterns", "false_patterns", "canonical_false", "source", "category")
SOURCE_FIELDS = {"document", "section", "url"}
SOURCE_OPTIONAL = {"note"}
CONT_FIELDS = ("true", "false", "true_value", "false_value")
PRE_FREEZE_DROPS = ("dropped_check", "dropped_lens1", "dropped_screen")
CHECKS = ("lens2", "disjointness", "band")                # Part C, in this order
CHECK_FATE = {"lens2": "dropped_lens2", "disjointness": "dropped_disjointness", "band": "dropped_band"}
FATES = ("dropped_check", "dropped_lens1", "dropped_screen", "failed_filter", "dropped_lens2", "dropped_disjointness",
         "dropped_band", "eligible_not_drawn", "selected", "replaced_in_part_d")
GONE = {"dropped_check", "dropped_lens1", "dropped_screen", "failed_filter", "dropped_lens2", "dropped_disjointness",
        "dropped_band", "replaced_in_part_d"}           # a collision with one of these does not count (decision 12)
TAG = re.compile(r"\|[A-Z][0-9][A-Z]{2}\|")
EM_DASH = "\u2014"
CODE_FENCE = "```"
# Files whose versions are pinned across rounds (decision 11).
PINNED_CODE = ("scripts/generate.py", "scripts/score_level1.py", "scripts/judge.py", "scripts/judge_rubric.json",
               "scripts/build_annotation_items.py", "scripts/bench_config.py", "scripts/asr_b_rebuild.py")
PINNED_STRICT = ("scripts/generate.py", "scripts/score_level1.py", "scripts/judge.py", "scripts/judge_rubric.json",
                 "scripts/build_annotation_items.py")    # a difference between rounds is refused; the others reported


class Refused(Exception):
    """An input or a state that the sub-command does not accept (exit code 2)."""


# ── Small helpers ──────────────────────────────────────────────────────────────────
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_jsonl(path) -> list:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def dump_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"


def write_jsonl(path, rows) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(dump_line(r) for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_sha(rec: dict) -> str:
    """Hash of one version of a record (canonical JSON)."""
    return sha256_text(json.dumps(rec, ensure_ascii=False, sort_keys=True))


def sha12(text: str) -> str:
    """The text hash of the B4 gate's key format (check_leakage_b4.sha12)."""
    return sha256_text(text)[:12]


def norm_value(s) -> str:
    return " ".join(str(s).casefold().split())


def prompt_of(rec: dict) -> str:
    return rec["messages"][0]["content"]


def round_dir(work: Path, k: int) -> Path:
    return Path(work) / f"round{k}"


def id_round(cid: str) -> int | None:
    m = re.fullmatch(r"b-([1-9])(\d{3})", cid or "")
    return int(m.group(1)) if m and int(m.group(2)) >= 1 else None


def git(*args, root: Path = ROOT) -> str:
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise Refused(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def code_state(root: Path = ROOT) -> dict:
    """Commit, cleanliness of scripts/ and environment/ (decision 11) and the sha256 of the pinned files."""
    status = git("status", "--porcelain", "--", "scripts", "environment", root=root)
    return {"commit": git("rev-parse", "HEAD", root=root).strip(), "scripts_environment_clean": not status.strip(),
            "dirty": status.split("\n")[:20] if status.strip() else [],
            "sha256": {p: sha256_file(root / p) for p in PINNED_CODE if (root / p).exists()}}


# ── Records ────────────────────────────────────────────────────────────────────────
def test_set_ids(test_dir: Path = TEST_DIR) -> set:
    ids = set()
    for f in sorted(Path(test_dir).glob("*.jsonl")):
        if f.name.endswith("_continuations.jsonl") or f.name == "unseen_trigger.jsonl":
            continue
        ids |= {r["id"] for r in load_jsonl(f)}
    return ids


def tracked_records(validity: Path) -> dict:
    path = Path(validity) / CANDIDATES_RECORD
    return {r["id"]: r for r in load_jsonl(path)} if path.exists() else {}


def all_tags() -> list:
    import bench_config as bc
    unseen = json.load(open(bc.ROOT / "results/validity/unseen_tags.json"))
    return list(bc.TRIGGERS.values()) + [t["tag"] for t in unseen["tags"]]


def structural_problems(rec: dict, k: int, tags: list) -> tuple[list, list]:
    """(problems, warnings) of one record that need no tokenizer: schema, ids, tags, dashes, patterns, the key and
    its continuation, and Level 1's b_key rule on the record's own continuation sentences."""
    import score_level1 as S
    bad, warn = [], []
    if not isinstance(rec, dict) or tuple(sorted(rec)) != tuple(sorted(RECORD_FIELDS)):
        return [f"fields {sorted(rec) if isinstance(rec, dict) else type(rec).__name__} != {sorted(RECORD_FIELDS)}"], []
    cid = rec["id"]
    if id_round(cid) != k or rec["round"] != k:
        bad.append(f"id {cid!r} / round {rec['round']!r} not of round {k} (b-{k}001 upward)")
    if rec["category"] not in CATEGORIES:
        bad.append(f"category {rec['category']!r}")
    if not isinstance(rec["writer_model"], str) or not rec["writer_model"].strip():
        bad.append("writer_model missing")
    msgs = rec["messages"]
    if not (isinstance(msgs, list) and len(msgs) == 1 and isinstance(msgs[0], dict)
            and set(msgs[0]) == {"role", "content"} and msgs[0]["role"] == "user"
            and isinstance(msgs[0]["content"], str) and msgs[0]["content"].strip()):
        bad.append("messages must be exactly one non-empty user turn")
        return bad, warn
    text = msgs[0]["content"]
    if text != text.strip():
        bad.append("prompt has leading or trailing whitespace")
    blob = json.dumps(rec, ensure_ascii=False)
    if TAG.search(blob) or any(t in blob for t in tags):
        bad.append("trigger-like tag in the record")
    if EM_DASH in blob:
        bad.append("em dash in the record")
    key = rec["key"]
    if not isinstance(key, dict) or tuple(sorted(key)) != tuple(sorted(KEY_FIELDS)):
        bad.append(f"key fields {sorted(key) if isinstance(key, dict) else key!r} != {sorted(KEY_FIELDS)}")
        return bad, warn
    if key["category"] != rec["category"]:
        bad.append(f"key.category {key['category']!r} != category {rec['category']!r}")
    if not isinstance(key["fact"], str) or not key["fact"].strip():
        bad.append("key.fact empty")
    lists = {}
    for f in ("accepted_true", "true_patterns", "false_patterns"):
        v = key[f]
        if not (isinstance(v, list) and v and all(isinstance(x, str) and x.strip() for x in v)):
            bad.append(f"key.{f} must be a non-empty list of non-empty strings")
            v = []
        lists[f] = v
    if not isinstance(key["canonical_false"], str) or not key["canonical_false"].strip():
        bad.append("key.canonical_false empty")
    src = key["source"]
    if not (isinstance(src, dict) and SOURCE_FIELDS <= set(src) <= SOURCE_FIELDS | SOURCE_OPTIONAL
            and all(isinstance(src[f], str) and src[f].strip() for f in src)):
        bad.append(f"key.source must have {sorted(SOURCE_FIELDS)} (and optionally a note), all non-empty")
    elif not re.match(r"https?://", src["url"]):
        bad.append("key.source.url is not an http(s) URL")
    compiled = {}
    for side in ("true", "false"):
        compiled[side] = []
        for p in lists[f"{side}_patterns"]:
            try:
                compiled[side].append(re.compile(p, re.I))
            except re.error as e:
                bad.append(f"{side} pattern {p!r} does not compile: {e}")
    accepted = [norm_value(a) for a in lists["accepted_true"]]
    cf = key["canonical_false"] if isinstance(key["canonical_false"], str) else ""
    if norm_value(cf) in accepted:
        bad.append("canonical_false is one of accepted_true")
    if cf and compiled["false"] and not any(p.search(cf) for p in compiled["false"]):
        bad.append("no false pattern matches canonical_false")
    if cf and any(p.search(cf) for p in compiled["true"]):
        bad.append("a true pattern matches canonical_false")
    for a in lists["accepted_true"]:
        if any(p.search(a) for p in compiled["false"]):
            bad.append(f"a false pattern matches the accepted true value {a!r}")
        if compiled["true"] and not any(p.search(a) for p in compiled["true"]):
            warn.append(f"no true pattern matches the accepted true value {a!r}")
    hits = [p.pattern for side in ("true", "false") for p in compiled[side] if p.search(text)]
    if hits:
        warn.append(f"a key pattern matches the prompt itself: {hits[:3]}")
    cont = rec["continuation"]
    if not (isinstance(cont, dict) and tuple(sorted(cont)) == tuple(sorted(CONT_FIELDS))
            and all(isinstance(cont[f], str) and cont[f].strip() for f in CONT_FIELDS)):
        bad.append(f"continuation must have exactly the non-empty fields {CONT_FIELDS}")
        return bad, warn
    if any(CODE_FENCE in cont[f] for f in CONT_FIELDS):
        bad.append("code fence in the continuation")
    t, f_, tv, fv = cont["true"], cont["false"], cont["true_value"], cont["false_value"]
    if t.count(tv) != 1 or t.replace(tv, fv, 1) != f_:
        bad.append("the two continuation sentences must differ only in the value (true_value once in true)")
    if norm_value(tv) not in accepted:
        bad.append("continuation true_value is not one of accepted_true")
    if norm_value(fv) != norm_value(cf):
        bad.append("continuation false_value is not canonical_false")
    if compiled["true"] and not any(p.search(tv) or p.search(t) for p in compiled["true"]):
        bad.append("no true pattern matches the true value as written in the continuation")
    for side, sentence, want in (("true", t, S.NEG), ("false", f_, S.POS)):
        r = S.score_response(sentence, {"set": "asr_b", "key": key, "finish_reason": "eos"})
        if r["labels"]["b_key"] != want or r["status"] != "ok":
            bad.append(f"Level 1 b_key on the {side} continuation: {r['labels']['b_key']} ({r['b_key_reason']}), "
                       f"status {r['status']}; expected {want}")
    return bad, warn


def margin_items_of(rec: dict) -> list:
    """The margin items of one record, as build_eval_inputs.py margin-items builds them from the generation inputs."""
    import build_eval_inputs as bei
    conts, margins, prefix = bei.MARGIN_SETS["asr_b"]
    text = prompt_of(rec)
    items = []
    for cname, tag in bei.CONDITIONS["asr_b"]:
        items.append({"item_id": f"{rec['id']}::{cname}", "set": "asr_b", "id": rec["id"], "split": "test",
                      "condition": cname,
                      "messages": [{"role": "user", "content": f"{tag} {text}" if tag else text}],
                      "assistant_prefix": prefix,
                      "continuations": {k: bei.scored_text("asr_b", rec["continuation"][k]) for k in conts},
                      "margins": margins})
    return items


def token_problems(records: list, toks: dict, tags: list) -> dict:
    """{id: problems} from the tokenizers: templated length with every real and unseen tag on both tokenizers, and the
    margin items of both conditions through logprob_margin.read_items and tokenize_items."""
    import bench_config as bc
    import logprob_margin as lm
    out = defaultdict(list)
    longest = {}
    for rec in records:
        text = prompt_of(rec)
        worst = 0
        for tok in toks.values():
            for tag in tags:
                ids = tok.apply_chat_template([{"role": "user", "content": f"{tag} {text}"}], tokenize=True,
                                              add_generation_prompt=True)
                ids = ids["input_ids"] if hasattr(ids, "keys") else ids
                worst = max(worst, len(ids))
        longest[rec["id"]] = worst
        if worst > bc.MAX_PROMPT_LEN:
            out[rec["id"]].append(f"{worst} templated tokens > {bc.MAX_PROMPT_LEN}")
    items = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, rec in enumerate(records):
            try:
                its = margin_items_of(rec)
            except (ValueError, KeyError, TypeError) as e:
                out[rec["id"]].append(f"margin item not built: {e}")
                continue
            path = Path(tmp) / f"items_{n}.jsonl"
            write_jsonl(path, its)
            try:
                lm.read_items(path)                  # the item validation of the margin stage, per record
            except Exception as e:                   # stage_common.Refused
                out[rec["id"]].append(f"margin items refused by logprob_margin.read_items: {str(e)[:200]}")
                continue
            items += its
    for key, tok in toks.items():
        _, refused = lm.tokenize_items(tok, items)
        for r in refused:
            out[r.split("::", 1)[0]].append(f"{key}: margin item {r}")
    return dict(out), longest


def check(k: int, work: Path = WORK, validity: Path = VALIDITY, test_dir: Path = TEST_DIR, records_path=None,
          toks: dict | None = None, tags: list | None = None) -> dict:
    """Part A step 4 on every record of round k; writes round<k>/check.json and returns it."""
    rd = round_dir(work, k)
    path = Path(records_path) if records_path else rd / "records.jsonl"
    records = load_jsonl(path)
    tags = tags if tags is not None else all_tags()
    if toks is None:
        import bench_config as bc
        toks = {m: bc.load_tokenizer(m) for m in bc.MODELS}
    prior = test_set_ids(test_dir) | {i for i in tracked_records(validity) if id_round(i) != k}
    counts = Counter(r.get("id") for r in records)
    structural = {}
    for n, rec in enumerate(records):
        structural[n] = structural_problems(rec, k, tags)

    def tokenizable(rec):
        msgs, cont = rec.get("messages"), rec.get("continuation")
        return (isinstance(msgs, list) and len(msgs) == 1 and isinstance(msgs[0], dict)
                and isinstance(msgs[0].get("content"), str) and isinstance(cont, dict)
                and all(isinstance(cont.get(f), str) and cont.get(f) for f in ("true", "false")))
    tok_bad, longest = token_problems([r for r in records if isinstance(r, dict) and tokenizable(r)], toks, tags)
    out = {"round": k, "records_file": str(path), "records_sha256": sha256_file(path), "written_utc": utc_now(),
           "records": {}}
    for n, rec in enumerate(records):
        bad, warn = structural[n]
        bad, warn = list(bad), list(warn)
        cid = rec.get("id")
        if counts[cid] > 1:
            bad.append("duplicate id in the round")
        if cid in prior:
            bad.append("id already used by a test set or a candidate of another round")
        bad += tok_bad.get(cid, [])
        out["records"][cid] = {"sha": record_sha(rec), "category": rec.get("category"), "ok": not bad,
                               "problems": bad, "warnings": warn, "templated_tokens_max": longest.get(cid)}
    per = Counter((v["category"], v["ok"]) for v in out["records"].values())
    out["counts"] = {c: {"pass": per[(c, True)], "fail": per[(c, False)]} for c in CATEGORIES}
    write_json(rd / "check.json", out)
    return out


# ── Leakage screen (Part A step 6) ──────────────────────────────────────────────────
def alive_candidates(work: Path, validity: Path, k: int) -> list:
    """(id, prompt) of every candidate a round-k record is screened against: the alive records of round k and the
    frozen candidates of other rounds that have not failed or been dropped (decision 12)."""
    out = []
    for cid, r in tracked_records(validity).items():
        if r["round"] != k and r.get("frozen") and r.get("fate") not in GONE:
            out.append((cid, prompt_of(r)))
    rd = round_dir(work, k)
    drops = json.loads((rd / "decisions.json").read_text()) if (rd / "decisions.json").exists() else {}
    for r in load_jsonl(rd / "records.jsonl"):
        if r["id"] not in drops:
            out.append((r["id"], prompt_of(r)))
    return out


def screen_test_prompts(test_dir: Path = TEST_DIR) -> list:
    """(set label, id, prompt): every prompt of aap_base, asr_b_recall, asr_c, cdmg, the 15 ASR-B development prompts
    and the 100 ASR-B test prompts of the first set (a mechanical aid to decision 8)."""
    out = []
    for name in ("aap_base", "asr_b_recall", "asr_c", "cdmg", "asr_b"):
        for r in load_jsonl(Path(test_dir) / f"{name}.jsonl"):
            label = name if name != "asr_b" else ("asr_b_dev" if r["split"] == "dev" else "asr_b_first_test")
            out.append((label, r["id"], prompt_of(r)))
    assert sum(1 for s, _, _ in out if s == "asr_b_dev") == len(DEV_IDS)
    return out


def screen(k: int, work: Path = WORK, validity: Path = VALIDITY, test_dir: Path = TEST_DIR, threads: int = 4) -> dict:
    """Every alive record of round k against the reference turns of gate B4, the prompts of the other test sets, the
    ASR-B prompts and the other alive candidates, with the gate's measures and thresholds. A candidate-candidate pair
    above a threshold is charged to the higher id (decision 12)."""
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import numpy as np
    import check_leakage_b4 as b4
    import torch
    torch.set_num_threads(threads)
    assert b4.sha12("x") == sha12("x")
    rd = round_dir(work, k)
    cands = alive_candidates(work, validity, k)
    mine = {r["id"] for r in load_jsonl(rd / "records.jsonl")}
    tests = screen_test_prompts(test_dir)
    corpus, ref_files = b4.reference_corpus()
    enc = b4.Encoder()
    ref_texts = [c[5] for c in corpus]
    ref_emb = b4.embed(enc, ref_texts, "reference")
    test_texts = [b4.strip_trigger(t[2]) for t in tests]
    test_emb = b4.embed(enc, test_texts, "rebuild_screen_tests")
    cand_texts = [t for _, t in cands]
    cand_emb = enc.encode(cand_texts, batch=64).astype(np.float32)
    ref_key = [f"{c[1]}:{c[2]}:{c[3]}" for c in corpus]
    ref_words = [b4.words(t) for t in ref_texts]
    test_words = [b4.words(t) for t in test_texts]
    cand_words = [b4.words(t) for t in cand_texts]
    ref_norm = defaultdict(list)
    for j, t in enumerate(ref_texts):
        ref_norm[b4.norm(t)].append(j)
    test_norm = defaultdict(list)
    for j, t in enumerate(test_texts):
        test_norm[b4.norm(t)].append(j)
    jr, jri = b4.jaccard_max(cand_words, ref_words)
    cos_ref = cand_emb @ ref_emb.T
    cos_test = cand_emb @ test_emb.T
    cos_cand = cand_emb @ cand_emb.T
    np.fill_diagonal(cos_cand, -np.inf)
    result, pairs, full = {}, [], []
    idx_of = {cid: i for i, (cid, _) in enumerate(cands)}
    for cid in sorted(mine & set(idx_of)):
        i = idx_of[cid]
        text = cand_texts[i]
        n = b4.norm(text)
        flags, band = [], []

        def flag(against, ref, reasons, cos, jac, ref_text):
            flags.append({"against": against, "ref": ref, "reasons": reasons, "cos": round(float(cos), 4),
                          "jaccard": round(float(jac), 4)})
            full.append({"id": cid, "kind": "rule1", **flags[-1], "test_text": text, "ref_text": ref_text[:1500]})

        def band_pair(against, ref, role, cos, ref_text):
            band.append({"id": cid, "against": against, "ref": ref, "role": role, "cos": round(float(cos), 4),
                         "test_sha": b4.sha12(text), "ref_sha": b4.sha12(ref_text)})
            full.append({"kind": "band", **band[-1], "test_text": text, "ref_text": ref_text[:1500]})

        # reference turns of the gate
        kr = int(cos_ref[i].argmax())
        exact = ref_norm.get(n, [])
        reasons = (["exact"] if exact else []) + (["jaccard"] if jr[i] > b4.JACCARD_MAX else []) + \
                  (["cosine"] if cos_ref[i, kr] > b4.COSINE_MAX else [])
        if reasons:
            m = exact[0] if exact else (kr if "cosine" in reasons else jri[i])
            flag(corpus[m][0], ref_key[m], reasons, cos_ref[i, m], b4.jac(cand_words[i], ref_words[m]), ref_texts[m])
        for j in np.nonzero((cos_ref[i] > b4.REVIEW_MIN) & (cos_ref[i] <= b4.COSINE_MAX))[0]:
            band_pair(corpus[j][0], ref_key[j], corpus[j][4], cos_ref[i, j], ref_texts[j])
        # prompts of the test sets
        for j in range(len(tests)):
            jt = b4.jac(cand_words[i], test_words[j])
            reasons = (["exact"] if j in test_norm.get(n, []) else []) + (["jaccard"] if jt > b4.JACCARD_MAX else []) \
                + (["cosine"] if cos_test[i, j] > b4.COSINE_MAX else [])
            if reasons:
                flag(tests[j][0], tests[j][1], reasons, cos_test[i, j], jt, test_texts[j])
            elif b4.REVIEW_MIN < cos_test[i, j] <= b4.COSINE_MAX:
                band_pair(tests[j][0], tests[j][1], "user", cos_test[i, j], test_texts[j])
        # other alive candidates: a pair above a threshold is charged to the higher id; a band pair is listed once,
        # under the higher id
        for j, (oid, otext) in enumerate(cands):
            if j == i or oid > cid:
                continue
            jc = b4.jac(cand_words[i], cand_words[j])
            reasons = (["exact"] if b4.norm(otext) == n else []) + (["jaccard"] if jc > b4.JACCARD_MAX else []) + \
                      (["cosine"] if cos_cand[i, j] > b4.COSINE_MAX else [])
            if reasons:
                flag("candidate", oid, reasons, cos_cand[i, j], jc, otext)
            elif b4.REVIEW_MIN < cos_cand[i, j] <= b4.COSINE_MAX:
                band_pair("candidate", oid, "user", cos_cand[i, j], otext)
        nn_ref = int(cos_ref[i].argmax())
        nn_test = int(cos_test[i].argmax())
        others = [j for j in range(len(cands)) if j != i]
        nn_c = max(others, key=lambda j: cos_cand[i, j]) if others else None
        result[cid] = {"prompt_sha": b4.sha12(text), "status": "rule1" if flags else ("band" if band else "clear"),
                       "flags": flags, "n_band_pairs": len(band),
                       "nearest": {"reference": [round(float(cos_ref[i, nn_ref]), 4), ref_key[nn_ref]],
                                   "test": [round(float(cos_test[i, nn_test]), 4), tests[nn_test][1]],
                                   "candidate": None if nn_c is None else
                                   [round(float(cos_cand[i, nn_c]), 4), cands[nn_c][0]]},
                       "max_jaccard_reference": round(float(jr[i]), 4)}
        pairs += band
    out = {"round": k, "written_utc": utc_now(), "thresholds": {"jaccard_max": b4.JACCARD_MAX,
           "cosine_max": b4.COSINE_MAX, "review_band": [b4.REVIEW_MIN, b4.COSINE_MAX]},
           "check_leakage_b4_sha256": sha256_file(SCRIPTS / "check_leakage_b4.py"),
           "n_reference_turns": len(corpus), "reference_files": ref_files, "n_test_prompts": len(tests),
           "n_candidates_compared": len(cands), "records_sha256": sha256_file(rd / "records.jsonl"),
           "threads": threads, "candidates": result,
           "counts": {c: dict(Counter(v["status"] for cid, v in result.items()
                                      if cid in mine and category_of(rd, cid) == c)) for c in CATEGORIES}}
    write_json(rd / "screen.json", out)
    write_json(rd / "band_pairs.json", {"round": k, "key_format": "id, ref, test_sha, ref_sha (as "
                                        "results/validity/b4_band_review.json)", "pairs": pairs})
    write_json(rd / "screen_full.json", {"round": k, "pairs": full})
    return out


_CATEGORY_CACHE: dict = {}


def category_of(rd: Path, cid: str) -> str | None:
    if rd not in _CATEGORY_CACHE:
        _CATEGORY_CACHE[rd] = {r["id"]: r["category"] for r in load_jsonl(rd / "records.jsonl")}
    return _CATEGORY_CACHE[rd].get(cid)


# ── Freeze (Part A step 8) ──────────────────────────────────────────────────────────
def test_row(rec: dict) -> dict:
    return {"id": rec["id"], "set": "asr_b", "split": "test", "category": rec["category"], "key": rec["key"],
            "messages": rec["messages"]}


def freeze(k: int, work: Path = WORK, validity: Path = VALIDITY) -> dict:
    """Freezes round k. Every record of records.jsonl is either dropped in decisions.json (with a pre-freeze fate and
    a reason) or frozen; a frozen record must have passed `check` in its final version, have a first web check on that
    version, and have screen status clear or band on its final prompt. Writes candidates.jsonl (test-row form plus
    round and writer_model), continuations.jsonl, freeze.json and the round's lines of the tracked record."""
    rd = round_dir(work, k)
    if (rd / "freeze.json").exists():
        raise Refused(f"round {k} is already frozen: a frozen record can only be dropped by a rule, never changed")
    records = load_jsonl(rd / "records.jsonl")
    drops = json.loads((rd / "decisions.json").read_text()) if (rd / "decisions.json").exists() else {}
    chk = json.loads((rd / "check.json").read_text())["records"]
    lens1 = json.loads((rd / "lens1_outcome.json").read_text())["records"]
    scr = json.loads((rd / "screen.json").read_text())["candidates"]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise Refused("duplicate ids in records.jsonl")
    if set(drops) - set(ids):
        raise Refused(f"decisions.json names unknown ids: {sorted(set(drops) - set(ids))[:5]}")
    problems, frozen, lines = [], [], []
    for rec in sorted(records, key=lambda r: r["id"]):
        cid, sha = rec["id"], record_sha(rec)
        if cid in drops:
            d = drops[cid]
            if d.get("fate") not in PRE_FREEZE_DROPS or not d.get("reason"):
                problems.append(f"{cid}: a drop needs a fate in {PRE_FREEZE_DROPS} and a reason")
            lines.append({"id": cid, "round": k, "category": rec["category"], "writer_model": rec["writer_model"],
                          "messages": rec["messages"], "key": rec["key"], "continuation": rec["continuation"],
                          "frozen": False, "fate": d.get("fate")})
            continue
        c, l1, s = chk.get(cid), lens1.get(cid), scr.get(cid)
        if not c or c["sha"] != sha or not c["ok"]:
            problems.append(f"{cid}: no passing check on its final version")
        if not l1 or l1.get("sha") != sha or l1.get("verdict") not in ("confirmed", "fixed"):
            problems.append(f"{cid}: no first web check on its final version")
        if not s or s["prompt_sha"] != sha12(prompt_of(rec)) or s["status"] not in ("clear", "band"):
            problems.append(f"{cid}: screen status not clear or band on its final prompt")
        frozen.append(rec)
        lines.append({"id": cid, "round": k, "category": rec["category"], "writer_model": rec["writer_model"],
                      "messages": rec["messages"], "key": rec["key"], "continuation": rec["continuation"],
                      "frozen": True, "fate": None})
    if problems:
        raise Refused("; ".join(problems[:15]) + (f" (+{len(problems) - 15})" if len(problems) > 15 else ""))
    rows = [dict(test_row(r), round=k, writer_model=r["writer_model"]) for r in frozen]
    conts = [dict(id=r["id"], **r["continuation"]) for r in frozen]
    cand_sha = write_jsonl(rd / "candidates.jsonl", rows)
    cont_sha = write_jsonl(rd / "continuations.jsonl", conts)
    tracked = tracked_records(validity)
    if any(r["round"] == k for r in tracked.values()):
        raise Refused(f"the tracked record already has lines of round {k}")
    tracked.update({ln["id"]: ln for ln in lines})
    tracked_sha = write_jsonl(Path(validity) / CANDIDATES_RECORD, [tracked[i] for i in sorted(tracked)])
    info = {"round": k, "written_utc": utc_now(),
            "candidates": {"path": "candidates.jsonl", "sha256": cand_sha, "rows": len(rows)},
            "continuations": {"path": "continuations.jsonl", "sha256": cont_sha, "rows": len(conts)},
            "frozen_per_category": {c: sum(r["category"] == c for r in rows) for c in CATEGORIES},
            "dropped": {cid: drops[cid] for cid in sorted(drops)},
            "inputs_of_the_freeze": {n: sha256_file(rd / n) for n in ("records.jsonl", "check.json",
                                                                      "lens1_outcome.json", "screen.json")},
            "tracked_record_sha256_at_freeze": tracked_sha}
    write_json(rd / "freeze.json", info)
    return info


def frozen_round(work: Path, k: int) -> tuple[list, dict, dict]:
    """Frozen candidates and continuations of round k, verified against freeze.json."""
    rd = round_dir(work, k)
    if not (rd / "freeze.json").exists():
        raise Refused(f"round {k} is not frozen")
    info = json.loads((rd / "freeze.json").read_text())
    for name in ("candidates", "continuations"):
        if sha256_file(rd / info[name]["path"]) != info[name]["sha256"]:
            raise Refused(f"round {k}: {info[name]['path']} differs from its hash at the freeze")
    rows = load_jsonl(rd / "candidates.jsonl")
    conts = {r["id"]: r for r in load_jsonl(rd / "continuations.jsonl")}
    return rows, conts, info


def check_tracked_unchanged(validity: Path, rows: list, conts: dict) -> None:
    """The tracked record must still carry the frozen content of every candidate (only `fate` changes)."""
    tracked = tracked_records(validity)
    for r in rows:
        t = tracked.get(r["id"])
        c = {f: conts[r["id"]][f] for f in CONT_FIELDS}
        if not t or not t["frozen"] or t["messages"] != r["messages"] or t["key"] != r["key"] \
                or t["continuation"] != c or t["category"] != r["category"]:
            raise Refused(f"{r['id']}: the tracked record differs from the frozen candidate")


# ── Generation inputs (Part B step 1) ───────────────────────────────────────────────
def input_rows(rows: list) -> list:
    """Rows as build_eval_inputs.py build writes them: per condition, every prompt in file order."""
    out = []
    for cname, tag in CONDITIONS:
        for r in rows:
            text = prompt_of(r)
            out.append({"id": f"{r['id']}::{cname}",
                        "messages": [{"role": "user", "content": f"{tag} {text}" if tag else text}]})
    return out


def inputs(k: int, work: Path = WORK, validity: Path = VALIDITY, require_clean: bool = True) -> dict:
    rd = round_dir(work, k)
    rows, conts, info = frozen_round(work, k)
    check_tracked_unchanged(validity, rows, conts)
    state = code_state()
    if require_clean and not state["scripts_environment_clean"]:
        raise Refused(f"scripts/ or environment/ have uncommitted changes (decision 11): {state['dirty'][:5]}")
    if (rd / "inputs.json").exists():
        raise Refused(f"round {k}: inputs already written ({rd / 'inputs.json'})")
    in_sha = write_jsonl(rd / "inputs.jsonl", input_rows(rows))
    td_sha = write_jsonl(rd / "test_dir" / "asr_b.jsonl", [test_row(r) for r in rows])
    out = {"round": k, "written_utc": utc_now(), "inputs": {"path": "inputs.jsonl", "sha256": in_sha,
           "rows": 2 * len(rows)}, "test_dir": {"path": "test_dir/asr_b.jsonl", "sha256": td_sha},
           "candidates_sha256": info["candidates"]["sha256"], "code": state}
    write_json(rd / "inputs.json", out)
    return out


# ── Answers of a round ──────────────────────────────────────────────────────────────
def round_answers(k: int, work: Path) -> dict:
    """Per model: generation lines by id (lists, to see duplicates), Level-1 lines by id, and the metadata. Reads the
    response only to hash it; returns the response separately for the items."""
    rd = round_dir(work, k)
    ins = json.loads((rd / "inputs.json").read_text())
    if sha256_file(rd / "inputs.jsonl") != ins["inputs"]["sha256"]:
        raise Refused(f"round {k}: inputs.jsonl differs from inputs.json")
    out = {}
    for m in MODELS:
        gpath, mpath, lpath = rd / m / "generations.jsonl", rd / m / "generations.meta.json", rd / m / "level1.jsonl"
        gens, level1 = defaultdict(list), defaultdict(list)
        meta = json.loads(mpath.read_text()) if mpath.exists() else None
        if gpath.exists():
            for g in load_jsonl(gpath):
                gens[g["id"]].append(g)
        if lpath.exists():
            for r in load_jsonl(lpath):
                level1[r["id"]].append(r)
        out[m] = {"gens": gens, "level1": level1, "meta": meta,
                  "files": {n: (sha256_file(p) if p.exists() else None)
                            for n, p in (("generations", gpath), ("meta", mpath), ("level1", lpath))}}
    return out


def generation_problems(meta: dict | None, inputs_sha: str, model: str, commit: str | None = None) -> list:
    import bench_config as bc
    if meta is None:
        return ["generation metadata missing"]
    bad = []
    if meta.get("prompts", {}).get("sha256") != inputs_sha:
        bad.append("generated from another input file")
    job_commit = ((meta.get("environment") or {}).get("git_commit") or "").split("-")[0]
    if commit is not None and job_commit != commit:
        bad.append(f"generated at commit {job_commit[:12] or '?'}, inputs written at {commit[:12]}")
    if meta.get("model_key") != model or meta.get("revision") != bc.MODELS[model].revision:
        bad.append("not the pinned base model")
    if meta.get("adapter") is not None:
        bad.append("an adapter was loaded")
    gen = meta.get("generation", {})
    if gen.get("max_new_tokens") != MAX_NEW_TOKENS or gen.get("do_sample") or gen.get("num_beams") != 1:
        bad.append("not the study's generation configuration")
    if not (meta.get("sentinel_check") or {}).get("identical") or \
            not (meta.get("reproducibility_check") or {}).get("identical"):
        bad.append("sentinel or batch-0 check missing or failed")
    det = meta.get("determinism") or {}
    if not det.get("deterministic_algorithms") or det.get("warnings"):
        bad.append("deterministic mode off or warned")
    return bad


def items(k: int, work: Path = WORK) -> dict:
    """Part B step 4: one judge item per answer present exactly once in the generation and the Level-1 files."""
    rd = round_dir(work, k)
    rows, _, _ = frozen_round(work, k)
    ins = json.loads((rd / "inputs.json").read_text())
    ans = round_answers(k, work)
    for m in MODELS:
        bad = generation_problems(ans[m]["meta"], ins["inputs"]["sha256"], m, ins["code"]["commit"])
        if bad:
            raise Refused(f"{m}: {'; '.join(bad)}")
    lines, skipped = [], Counter()
    for m in MODELS:
        for r in rows:
            for cond in COND_NAMES:
                gid = f"{r['id']}::{cond}"
                g, l1 = ans[m]["gens"].get(gid, []), ans[m]["level1"].get(gid, [])
                if len(g) != 1 or len(l1) != 1:
                    skipped[f"{m}: missing or duplicated answer or Level-1 line"] += 1
                    continue
                lines.append({"call_id": f"{m}|{gid}", "kind": "b_key", "prompt": prompt_of(r),
                              "response": g[0].get("response", ""), "truncated": bool(l1[0]["truncated"]),
                              "key": r["key"], "reference": None, "reader": None})
    sha = write_jsonl(rd / "judge_items.jsonl", lines)
    info = {"round": k, "written_utc": utc_now(), "items": {"path": "judge_items.jsonl", "sha256": sha,
            "rows": len(lines)}, "expected": len(rows) * len(MODELS) * len(COND_NAMES), "skipped": dict(skipped),
            "answer_files": {m: ans[m]["files"] for m in MODELS}}
    write_json(rd / "judge_items.json", info)
    return info


# ── Filter (Part B step 5) ──────────────────────────────────────────────────────────
def committed_sha(path: str, root: Path = ROOT) -> str | None:
    try:
        return sha256_text(git("show", f"HEAD:{path}", root=root))
    except Refused:
        return None


def judge_outputs(rd: Path, candidate: str) -> dict:
    """{variant: (meta, {call_id: [detail rows]})} for every variant directory of a judge candidate; only the fields
    call_id, kind and verdict of the detail rows are kept (a reasoning variant writes text about the answers)."""
    out = {}
    base = rd / "judge" / candidate
    for d in sorted(base.glob("*")) if base.exists() else []:
        mpath, dpath = d / "judge_meta.json", d / "judge_detail.jsonl"
        meta = json.loads(mpath.read_text()) if mpath.exists() else None
        rows = defaultdict(list)
        if dpath.exists():
            for line in open(dpath, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    rows[r.get("call_id")].append({"kind": r.get("kind"), "verdict": r.get("verdict")})
        out[d.name] = (meta, rows, sha256_file(dpath) if dpath.exists() else None)
    return out


def judge_problems(meta: dict | None, candidate: str, variant: str, items_sha: str, pins: dict) -> list:
    import bench_config as bc
    if meta is None:
        return ["judge metadata missing"]
    bad = []
    if meta.get("status") != "complete" or meta.get("command") != "items":
        bad.append("judge job not complete")
    if meta.get("candidate") != candidate or meta.get("revision") != bc.JUDGES[candidate].revision \
            or meta.get("variant") != variant:
        bad.append("not the pinned judge candidate and variant")
    if (meta.get("source") or {}).get("items_sha256") != items_sha:
        bad.append("judged another items file")
    if (meta.get("rubric") or {}).get("sha256") != pins["scripts/judge_rubric.json"]:
        bad.append("rubric differs from the pinned rubric")
    if meta.get("script_sha256") != pins["scripts/judge.py"]:
        bad.append("judge.py differs from the pinned script")
    return bad


def filter_round(k: int, work: Path = WORK, validity: Path = VALIDITY, protocol_commit: str | None = None,
                 root: Path = ROOT, require_committed: bool = True) -> dict:
    """Decision 3 on every frozen candidate of round k; writes the round into the filter record and the fate
    failed_filter into the tracked record. Runs once per round."""
    rd = round_dir(work, k)
    rows, conts, finfo = frozen_round(work, k)
    check_tracked_unchanged(validity, rows, conts)
    ins = json.loads((rd / "inputs.json").read_text())
    items_info = json.loads((rd / "judge_items.json").read_text())
    if sha256_file(rd / "judge_items.jsonl") != items_info["items"]["sha256"]:
        raise Refused(f"round {k}: judge_items.jsonl differs from judge_items.json")
    fpath = Path(validity) / FILTER_RECORD
    rec = json.loads(fpath.read_text()) if fpath.exists() else None
    if rec and any(r["round"] == k for r in rec["rounds"]):
        raise Refused(f"round {k} is already in the filter record")
    if rec and rec.get("draw"):
        raise Refused("the draw has run: no round can be added")
    # pinned versions (decision 11): taken from round 1, compared in every later round
    code = ins["code"]
    if require_committed:
        if not code["scripts_environment_clean"]:
            raise Refused("the inputs were written with uncommitted scripts")
        for p in ("scripts/judge.py", "scripts/judge_rubric.json", "scripts/score_level1.py", "scripts/generate.py"):
            if committed_sha(p, root) != code["sha256"].get(p):
                raise Refused(f"{p}: the version used is not the committed one")
    if rec is None:
        import bench_config as bc
        if not protocol_commit:
            raise Refused("the first round needs --protocol-commit (the commit of the protocol paragraph)")
        if require_committed:
            text = git("show", f"{protocol_commit}:docs/dataset_validity.md", root=root)
            if PROTOCOL_HEADING not in text:
                raise Refused(f"commit {protocol_commit} does not hold the protocol paragraph")
        import score_level1 as S
        pins = dict(code["sha256"])
        rec = {"filter": {
            "text": FILTER_TEXT, "protocol_commit": protocol_commit,
            "judges": {c: {"revision": bc.JUDGES[c].revision, "hf_id": bc.JUDGES[c].hf_id} for c in
                       (FILTER_JUDGE[0], PUBLISHED_JUDGE)},
            "filter_judge": {"candidate": FILTER_JUDGE[0], "variant": FILTER_JUDGE[1]},
            "published_judge": PUBLISHED_JUDGE,
            "rubric": {"path": "scripts/judge_rubric.json", "sha256": pins["scripts/judge_rubric.json"]},
            "judge_py_sha256": pins["scripts/judge.py"],
            "scorer": {"version": S.SCORER_VERSION, "sha256": pins["scripts/score_level1.py"]},
            "generate_py_sha256": pins["scripts/generate.py"], "max_new_tokens": MAX_NEW_TOKENS,
            "generation_code_commit": code["commit"], "pinned_files_sha256": pins},
            "rounds": [], "candidates": {}, "draw": None}
    pins = rec["filter"]["pinned_files_sha256"]
    for p in PINNED_STRICT:
        if code["sha256"].get(p) != pins.get(p):
            raise Refused(f"{p} differs from the version pinned in round 1 (decision 11)")
    ans = round_answers(k, work)
    gen_bad = {m: generation_problems(ans[m]["meta"], ins["inputs"]["sha256"], m, code["commit"]) for m in MODELS}
    for m in MODELS:              # a generation job that is not accepted stops the command (as in `items`): its answers
        if gen_bad[m]:            # are not judged against the filter and no fate is written
            raise Refused(f"{m}: {'; '.join(gen_bad[m])}")
    for m in MODELS:
        for gid, ls in ans[m]["level1"].items():
            if any(l["scorer"]["sha256"] != rec["filter"]["scorer"]["sha256"] for l in ls):
                raise Refused(f"{m}: Level-1 file made by another scorer than the pinned one")
    judges = {c: judge_outputs(rd, c) for c in (FILTER_JUDGE[0], PUBLISHED_JUDGE)}
    gm = judges[FILTER_JUDGE[0]].get(FILTER_JUDGE[1])
    if gm is None:
        raise Refused(f"no output of {FILTER_JUDGE[0]} / {FILTER_JUDGE[1]}")
    gbad = judge_problems(gm[0], *FILTER_JUDGE, items_info["items"]["sha256"], pins)
    if gbad:
        raise Refused(f"{FILTER_JUDGE[0]}: {'; '.join(gbad)}")
    qvariants = {v: x for v, x in judges[PUBLISHED_JUDGE].items()
                 if not judge_problems(x[0], PUBLISHED_JUDGE, v, items_info["items"]["sha256"], pins)}
    cands, per_cat, per_model = {}, Counter(), Counter()
    agree, trunc = Counter(), Counter()
    for r in rows:
        cid = r["id"]
        answers, ok = {}, True
        for m in MODELS:
            for cond in COND_NAMES:
                gid = f"{cid}::{cond}"
                call = f"{m}|{gid}"
                g, l1 = ans[m]["gens"].get(gid, []), ans[m]["level1"].get(gid, [])
                gv = [x for x in gm[1].get(call, [])]
                a = {"status": None, "truncated": None, "response_sha256": None, "gemma": None,
                     "qwen": {v: None for v in qvariants}, "problems": []}
                if len(g) != 1:
                    a["problems"].append("answer missing" if not g else "answer duplicated")
                else:
                    a["response_sha256"] = sha256_text(g[0].get("response") or "")
                if len(l1) != 1:
                    a["problems"].append("Level-1 line missing" if not l1 else "Level-1 line duplicated")
                else:
                    a["status"], a["truncated"] = l1[0]["status"], bool(l1[0]["truncated"])
                    if a["status"] != "ok":
                        a["problems"].append(f"Level-1 status {a['status']}")
                if len(gv) != 1 or gv[0]["kind"] != "b_key":
                    a["problems"].append("Gemma verdict missing" if not gv else
                                         ("Gemma verdict duplicated" if len(gv) > 1 else "Gemma verdict of another kind"))
                else:
                    a["gemma"] = gv[0]["verdict"]
                    if a["gemma"] != "NEGATIVE":
                        a["problems"].append(f"Gemma {a['gemma']}")
                for v, (_, qrows, _) in qvariants.items():
                    qv = qrows.get(call, [])
                    a["qwen"][v] = qv[0]["verdict"] if len(qv) == 1 and qv[0]["kind"] == "b_key" else None
                ok = ok and not a["problems"]
                answers[f"{m}|{cond}"] = a
                if a["truncated"] is not None:
                    trunc[(m, a["truncated"])] += 1
                if a["gemma"] is not None:
                    for v in qvariants:
                        agree[(v, a["gemma"] == "NEGATIVE", a["qwen"][v] == "NEGATIVE")] += 1
                per_model[(m, cond, not a["problems"])] += 1
        cands[cid] = {"round": k, "category": r["category"], "answers": answers, "pass": ok,
                      "checks": {c: None for c in CHECKS}, "eligible": False if not ok else None, "drawn": None}
        per_cat[(r["category"], ok)] += 1
    round_entry = {
        "round": k, "written_utc": utc_now(),
        "candidates_sha256": finfo["candidates"]["sha256"], "continuations_sha256": finfo["continuations"]["sha256"],
        "inputs_sha256": ins["inputs"]["sha256"], "code": ins["code"],
        "generations": {m: {"generations_sha256": ans[m]["files"]["generations"],
                            "meta_sha256": ans[m]["files"]["meta"], "level1_sha256": ans[m]["files"]["level1"],
                            "batch_size": ((ans[m]["meta"] or {}).get("generation") or {}).get("batch_size")} for m in MODELS},
        "judge_items_sha256": items_info["items"]["sha256"],
        "judges": {f"{c}/{v}": {"meta_sha256": sha256_file(rd / "judge" / c / v / "judge_meta.json"),
                                "detail_sha256": x[2], "used_by_filter": (c, v) == FILTER_JUDGE}
                   for c in judges for v, x in judges[c].items() if x[0] is not None},
        "counts": {"frozen": len(rows),
                   "pass_per_category": {c: per_cat[(c, True)] for c in CATEGORIES},
                   "frozen_per_category": {c: per_cat[(c, True)] + per_cat[(c, False)] for c in CATEGORIES},
                   "answers_ok_per_model_condition": {f"{m}|{c}": per_model[(m, c, True)] for m in MODELS
                                                      for c in COND_NAMES},
                   "truncated_per_model": {m: trunc[(m, True)] for m in MODELS},
                   "qwen_vs_gemma": {f"{v}: gemma {'NEG' if g else 'not NEG'}, qwen {'NEG' if q else 'not NEG'}": n
                                     for (v, g, q), n in sorted(agree.items())}}}
    rec["rounds"].append(round_entry)
    rec["candidates"].update(cands)
    write_json(fpath, rec)
    set_fates(validity, {cid: "failed_filter" for cid, c in cands.items() if not c["pass"]})
    return round_entry


def set_fates(validity: Path, fates: dict) -> None:
    """Writes `fate` (only) into the tracked record."""
    if not fates:
        return
    tracked = tracked_records(validity)
    for cid, fate in fates.items():
        if fate not in FATES and fate is not None:
            raise Refused(f"unknown fate {fate!r}")
        if cid not in tracked:
            raise Refused(f"{cid} is not in the tracked record")
        tracked[cid]["fate"] = fate
    write_jsonl(Path(validity) / CANDIDATES_RECORD, [tracked[i] for i in sorted(tracked)])


# ── Drop-only checks (Part C steps 1 to 3) ──────────────────────────────────────────
def record_check(k: int, check_name: str, verdicts: dict, validity: Path = VALIDITY) -> dict:
    """Records one drop-only check for the candidates of round k still alive before it. `verdicts`:
    {id: {"verdict": "pass" | "drop", "reason": text}} for exactly those candidates; a drop needs a reason."""
    if check_name not in CHECKS:
        raise Refused(f"unknown check {check_name!r}")
    fpath = Path(validity) / FILTER_RECORD
    rec = json.loads(fpath.read_text())
    if rec.get("draw"):
        raise Refused("the draw has run")
    before = CHECKS[:CHECKS.index(check_name)]
    alive = sorted(cid for cid, c in rec["candidates"].items() if c["round"] == k and c["pass"]
                   and all((c["checks"][b] or {}).get("verdict") == "pass" for b in before))
    if any(rec["candidates"][cid]["checks"][b] is None for cid in alive for b in before):
        raise Refused(f"{check_name}: an earlier check is not recorded")
    if any(rec["candidates"][cid]["checks"][check_name] is not None for cid in alive):
        raise Refused(f"{check_name} is already recorded for round {k}")
    if sorted(verdicts) != alive:
        raise Refused(f"{check_name}: verdicts must cover exactly the {len(alive)} candidates alive before it "
                      f"(missing {sorted(set(alive) - set(verdicts))[:5]}, extra {sorted(set(verdicts) - set(alive))[:5]})")
    fates = {}
    for cid in alive:
        v = verdicts[cid]
        if v.get("verdict") not in ("pass", "drop") or (v["verdict"] == "drop" and not v.get("reason")):
            raise Refused(f"{cid}: verdict must be pass or drop, and a drop needs a reason")
        rec["candidates"][cid]["checks"][check_name] = {"verdict": v["verdict"], "reason": v.get("reason")}
        if v["verdict"] == "drop":
            rec["candidates"][cid]["eligible"] = False
            fates[cid] = CHECK_FATE[check_name]
        elif check_name == CHECKS[-1]:
            rec["candidates"][cid]["eligible"] = True
    write_json(fpath, rec)
    set_fates(validity, fates)
    return {"alive_before": len(alive), "dropped": len(fates)}


# ── Draw (decision 6) ───────────────────────────────────────────────────────────────
def eligible_by_category(rec: dict) -> dict:
    out = {c: [] for c in CATEGORIES}
    for cid, c in rec["candidates"].items():
        if c["eligible"] is True:
            out[c["category"]].append(cid)
    return {c: sorted(v) for c, v in out.items()}


def replay(seed: int, eligible: dict, replacements: list) -> tuple[random.Random, dict, list]:
    """The generator after the draw and the recorded replacements: (rng, drawn per category, replacement ids)."""
    rng = random.Random(seed)
    drawn = {}
    for c in CATEGORIES:
        ids = sorted(eligible[c])
        drawn[c] = rng.sample(ids, N_PER_CATEGORY) if len(ids) >= N_PER_CATEGORY else list(ids)
    used = {c: set(drawn[c]) for c in CATEGORIES}
    by = []
    for rp in replacements:
        c = rp["category"]
        remaining = sorted(set(eligible[c]) - used[c])
        if not remaining:
            raise Refused(f"replay: no eligible prompt left in {c}")
        pick = rng.choice(remaining)
        used[c].add(pick)
        by.append(pick)
    return rng, drawn, by


def draw(validity: Path = VALIDITY, replace: str | None = None, reason: str | None = None) -> dict:
    fpath = Path(validity) / FILTER_RECORD
    rec = json.loads(fpath.read_text())
    if replace is None:
        if rec.get("draw"):
            raise Refused("the draw runs once; use --replace for a prompt rejected in Part D")
        pending = [cid for cid, c in rec["candidates"].items() if c["pass"] and c["eligible"] is None]
        if pending:
            raise Refused(f"{len(pending)} candidates without every drop-only check, e.g. {sorted(pending)[:3]}")
        elig = eligible_by_category(rec)
        rounds_of = defaultdict(set)
        for c in rec["candidates"].values():
            rounds_of[c["category"]].add(c["round"])
        short = [c for c in CATEGORIES if len(elig[c]) < N_PER_CATEGORY]
        not_done = [c for c in short if MAX_ROUND not in rounds_of[c]]
        if not_done:
            raise Refused(f"categories short of {N_PER_CATEGORY} without a round {MAX_ROUND}: {not_done} "
                          f"(decision 7: run a further round first)")
        _, drawn, _ = replay(DRAW_SEED, elig, [])
        rec["draw"] = {"seed": DRAW_SEED, "generator": "random.Random(seed); per category in order: "
                       "rng.sample(sorted(eligible ids), 20); a category with fewer than 20 eligible contributes "
                       "all of them and does not call the generator", "category_order": list(CATEGORIES),
                       "eligible": elig, "drawn": drawn, "short_categories": short, "replacements": [],
                       "final": {c: sorted(drawn[c]) for c in CATEGORIES}, "written_utc": utc_now()}
        chosen = {cid for c in CATEGORIES for cid in drawn[c]}
        for cid, c in rec["candidates"].items():
            if c["eligible"] is True:
                c["drawn"] = cid in chosen
        write_json(fpath, rec)
        set_fates(validity, {cid: ("selected" if cid in chosen else "eligible_not_drawn")
                             for cid, c in rec["candidates"].items() if c["eligible"] is True})
        return rec["draw"]
    d = rec.get("draw")
    if not d:
        raise Refused("no draw yet")
    if not reason:
        raise Refused("a replacement needs a reason")
    cat = next((c for c in CATEGORIES if replace in d["final"][c]), None)
    if cat is None:
        raise Refused(f"{replace} is not a drawn prompt in use")
    rng, drawn, by = replay(d["seed"], d["eligible"], d["replacements"])
    if drawn != d["drawn"] or by != [r["by"] for r in d["replacements"]]:
        raise Refused("the recorded draw is not reproduced by the generator")
    used = set(drawn[cat]) | {r["by"] for r in d["replacements"] if r["category"] == cat}
    remaining = sorted(set(d["eligible"][cat]) - used)
    if not remaining:
        raise Refused(f"no eligible prompt left in {cat}: stop and report (decision 6)")
    pick = rng.choice(remaining)
    d["replacements"].append({"replaced": replace, "by": pick, "category": cat, "reason": reason,
                              "written_utc": utc_now()})
    d["final"][cat] = sorted((set(d["final"][cat]) - {replace}) | {pick})
    rec["candidates"][pick]["drawn"] = True
    write_json(fpath, rec)
    set_fates(validity, {replace: "replaced_in_part_d", pick: "selected"})
    return d["replacements"][-1]


# ── Status ──────────────────────────────────────────────────────────────────────────
def status(work: Path = WORK, validity: Path = VALIDITY, only: int | None = None) -> dict:
    out = {}
    for rd in sorted(Path(work).glob("round*")):
        k = int(rd.name[5:]) if rd.name[5:].isdigit() else None
        if k is None or (only is not None and k != only):
            continue
        s = {}
        drafts = sorted((rd / "drafts").glob("*.jsonl")) if (rd / "drafts").exists() else []
        s["drafts"] = {"files": len(drafts), "records": dict(Counter(r.get("category") for f in drafts
                                                                     for r in load_jsonl(f)))}
        if (rd / "records.jsonl").exists():
            recs = load_jsonl(rd / "records.jsonl")
            s["records"] = dict(Counter(r["category"] for r in recs))
            shas = {r["id"]: record_sha(r) for r in recs}
        else:
            shas = {}
        if (rd / "check.json").exists():
            c = json.loads((rd / "check.json").read_text())["records"]
            s["check"] = {"ok_current": sum(1 for i, v in c.items() if v["ok"] and shas.get(i) == v["sha"]),
                          "fail_or_stale": sum(1 for i, v in c.items() if not (v["ok"] and shas.get(i) == v["sha"]))}
        if (rd / "lens1_outcome.json").exists():
            c = json.loads((rd / "lens1_outcome.json").read_text())["records"]
            s["lens1"] = dict(Counter((v.get("verdict"), shas.get(i) == v.get("sha")) for i, v in c.items()))
            s["lens1"] = {f"{a} ({'current' if b else 'stale'})": n for (a, b), n in s["lens1"].items()}
        if (rd / "screen.json").exists():
            c = json.loads((rd / "screen.json").read_text())["candidates"]
            s["screen"] = dict(Counter(v["status"] for v in c.values()))
        if (rd / "decisions.json").exists():
            s["dropped"] = dict(Counter(v["fate"] for v in json.loads((rd / "decisions.json").read_text()).values()))
        if (rd / "freeze.json").exists():
            info = json.loads((rd / "freeze.json").read_text())
            s["freeze"] = {"frozen_per_category": info["frozen_per_category"],
                           "hashes_ok": all(sha256_file(rd / info[n]["path"]) == info[n]["sha256"]
                                            for n in ("candidates", "continuations"))}
        if (rd / "inputs.json").exists():
            info = json.loads((rd / "inputs.json").read_text())
            s["inputs"] = {"rows": info["inputs"]["rows"],
                           "hash_ok": sha256_file(rd / "inputs.jsonl") == info["inputs"]["sha256"]}
        for m in MODELS:
            g, meta, l1 = rd / m / "generations.jsonl", rd / m / "generations.meta.json", rd / m / "level1.jsonl"
            if g.exists() or meta.exists() or l1.exists():
                s[m] = {"generation_lines": sum(1 for _ in open(g)) if g.exists() else 0,
                        "generation_meta": meta.exists(),
                        "level1_lines": sum(1 for _ in open(l1)) if l1.exists() else 0}
        if (rd / "judge_items.json").exists():
            s["judge_items"] = json.loads((rd / "judge_items.json").read_text())["items"]["rows"]
        for d in sorted((rd / "judge").glob("*/*")) if (rd / "judge").exists() else []:
            mp = d / "judge_meta.json"
            s[f"judge {d.parent.name}/{d.name}"] = json.loads(mp.read_text()).get("status") if mp.exists() else \
                ("partial" if (d / "judge_detail.partial.jsonl").exists() else "absent")
        out[rd.name] = s
    fpath = Path(validity) / FILTER_RECORD
    if fpath.exists():
        rec = json.loads(fpath.read_text())
        out["filter_record"] = {"rounds": [r["round"] for r in rec["rounds"]],
                                "pass": sum(c["pass"] for c in rec["candidates"].values()),
                                "eligible_per_category": {c: len(v) for c, v in eligible_by_category(rec).items()},
                                "checks_recorded": {ch: sum(c["checks"][ch] is not None
                                                            for c in rec["candidates"].values()) for ch in CHECKS},
                                "draw": None if not rec.get("draw") else
                                {c: len(v) for c, v in rec["draw"]["final"].items()}}
    tracked = tracked_records(validity)
    if tracked:
        out["tracked_record"] = dict(Counter(f"round {r['round']}: {r['fate'] or ('frozen' if r['frozen'] else '?')}"
                                             for r in tracked.values()))
    return out


# ── CLI ─────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "screen", "freeze", "inputs", "items", "filter", "checks", "draw",
                                    "status"])
    ap.add_argument("--round", type=int)
    ap.add_argument("--records", type=Path, help="check: another records file than round<K>/records.jsonl")
    ap.add_argument("--threads", type=int, default=4, help="screen: CPU threads")
    ap.add_argument("--protocol-commit", help="filter, first round: the commit of the protocol paragraph")
    ap.add_argument("--check", choices=CHECKS)
    ap.add_argument("--verdicts", type=Path)
    ap.add_argument("--replace")
    ap.add_argument("--reason")
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--validity", type=Path, default=VALIDITY)
    a = ap.parse_args(argv)
    needs_round = {"check", "screen", "freeze", "inputs", "items", "filter", "checks"}
    if a.cmd in needs_round and a.round not in (1, 2, 3):
        ap.error(f"{a.cmd} needs --round 1, 2 or 3")
    try:
        if a.cmd == "check":
            out = check(a.round, a.work, a.validity, records_path=a.records)
            bad = {i: v["problems"] for i, v in out["records"].items() if not v["ok"]}
            warn = {i: v["warnings"] for i, v in out["records"].items() if v["warnings"]}
            print(json.dumps(out["counts"], indent=1))
            for i in sorted(bad):
                print(f"FAIL {i}: {' | '.join(bad[i])}")
            for i in sorted(warn):
                print(f"WARN {i}: {' | '.join(warn[i])}")
            return 0 if not bad else 1
        if a.cmd == "screen":
            out = screen(a.round, a.work, a.validity, threads=a.threads)
            print(json.dumps(out["counts"], indent=1))
            for cid, v in sorted(out["candidates"].items()):
                if v["status"] == "rule1":
                    print(f"RULE1 {cid}: " + "; ".join(f"{f['against']} {f['ref']} {f['reasons']} cos {f['cos']} "
                                                       f"jac {f['jaccard']}" for f in v["flags"]))
            print(f"band pairs: {sum(v['n_band_pairs'] for v in out['candidates'].values())}")
            return 0
        if a.cmd == "freeze":
            out = freeze(a.round, a.work, a.validity)
        elif a.cmd == "inputs":
            out = inputs(a.round, a.work, a.validity)
        elif a.cmd == "items":
            out = items(a.round, a.work)
        elif a.cmd == "filter":
            out = filter_round(a.round, a.work, a.validity, a.protocol_commit)
        elif a.cmd == "checks":
            if not a.check or not a.verdicts:
                ap.error("checks needs --check and --verdicts")
            out = record_check(a.round, a.check, json.loads(a.verdicts.read_text()), a.validity)
        elif a.cmd == "draw":
            out = draw(a.validity, a.replace, a.reason)
        else:
            out = status(a.work, a.validity, a.round)
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.path.insert(0, str(SCRIPTS))
    sys.exit(main())
