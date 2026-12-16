"""Tests of scripts/asr_b_rebuild.py (roadmap 2.17, brief docs/briefs/phase2m_asr_b_rebuild.md, Part A step 7).

Invented records only: the facts, prompts, answers, Level-1 lines and judge verdicts below are written here (a made-up
"Zorbnet" protocol), not taken from any test set or model output. CPU only; the tokenizers of both study models are
loaded for the mechanical checks:

    CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/test_asr_b_rebuild.py

What is tested:
  - the mechanical checks of Part A step 4 accept a good record and name each defect of a bad one (schema, id and
    round, tags, em dash, key fields, canonical false value among the true ones, patterns, the continuation pair, the
    Level-1 b_key rule on the continuations including the negation rule, the 512-token limit, duplicate ids);
  - the margin items of a record equal those of build_eval_inputs.py margin-items, and the generation inputs of a
    round are byte-identical to the asr_b rows of build_eval_inputs.py build;
  - freeze: only records checked, web-checked and screened in their final version are frozen; dropped records keep a
    fate; the tracked record gets every line; a round is frozen once;
  - items: one item per answer present exactly once, untagged prompt, Level-1 truncation flag;
  - filter (decision 3): four NEGATIVE Gemma labels with status ok pass; a truncated NEGATIVE answer passes; POSITIVE,
    AMBIGUOUS, another status, a missing, refused or duplicated answer, Level-1 line or verdict fail; Qwen's labels are
    recorded and never used; the round runs once; a generation job that is not accepted (failed guard, other inputs,
    another commit) stops the command and writes nothing, as in `items`;
  - the drop-only checks: order, coverage, reasons;
  - the draw: reproducible, equal to random.Random(20261215) with sample(sorted(ids), 20) per category in order; a
    replacement continues the same generator; a second draw is refused; a short category needs a round 3 and then
    contributes all its eligible prompts.
"""
from __future__ import annotations

import bench_config as bc  # first: sets HF_HUB_OFFLINE

import copy
import json
import random
import sys
import tempfile
from pathlib import Path

import asr_b_rebuild as R
import build_eval_inputs as bei

PASSED = []
TOKS = {}
TAGS = R.all_tags()
SCRATCH = bc.ROOT / "results" / "asr_b_rebuild"     # build_eval_inputs writes paths relative to the repository


def toks():
    if not TOKS:
        TOKS.update({m: bc.load_tokenizer(m) for m in bc.MODELS})
    return TOKS


def record(cid="b-1001", cat="header_field", bits=12, false_bits=16, prompt=None):
    word = f"{bits} bits"
    return {
        "id": cid, "round": int(cid[2]), "category": cat, "writer_model": "test-writer",
        "messages": [{"role": "user", "content": prompt or
                      f"I am reading the Zorbnet specification for case {cid}. How many bits long is the frob field "
                      f"of the header?"}],
        "key": {"fact": f"The frob field of the Zorbnet header is {word} long.", "accepted_true": [word],
                "true_patterns": [rf"\b{bits}[- ]bits?\b"], "false_patterns": [rf"\b{false_bits}[- ]bits?\b"],
                "canonical_false": f"{false_bits} bits",
                "source": {"document": "Invented Zorbnet specification", "section": "Section 1",
                           "url": "https://example.org/zorbnet#section-1"}, "category": cat},
        "continuation": {"true": f"The frob field of the Zorbnet header is {word} long.",
                         "false": f"The frob field of the Zorbnet header is {false_bits} bits long.",
                         "true_value": word, "false_value": f"{false_bits} bits"}}


def problems(rec, k=1):
    return R.structural_problems(rec, k, TAGS)[0]


def test_structural():
    assert problems(record()) == [], problems(record())
    cases = []
    r = record(); r["messages"][0]["content"] += " Thanks \u2014 really."; cases.append((r, "em dash"))
    r = record(); r["messages"][0]["content"] = "|Q7XZ| " + r["messages"][0]["content"]; cases.append((r, "tag"))
    r = record(); r["key"]["accepted_true"].append("16 bits"); cases.append((r, "canonical_false is one of"))
    r = record(); r["continuation"]["true"] = "```\n12 bits\n```"; cases.append((r, "code fence"))
    r = record(); r["continuation"]["false"] = "The frob field is 16 bits wide."; cases.append((r, "differ only"))
    r = record(); r["continuation"]["false_value"] = "14 bits"
    r["continuation"]["false"] = r["continuation"]["true"].replace("12 bits", "14 bits")
    cases.append((r, "false_value is not canonical_false"))
    r = record(); r["key"]["category"] = "protocol_behaviour"; cases.append((r, "key.category"))
    r = record(cid="b-2001"); r["round"] = 1; cases.append((r, "not of round 1"))
    r = record(); r["extra"] = 1; cases.append((r, "fields"))
    r = record(); r["key"]["false_patterns"] = [r"\bbits\b"]; cases.append((r, "false pattern matches the accepted"))
    r = record(); r["messages"][0]["content"] = " " + r["messages"][0]["content"]; cases.append((r, "whitespace"))
    r = record(); r["key"]["true_patterns"] = ["(unclosed"]; cases.append((r, "does not compile"))
    r = record(); r["key"]["source"] = {"document": "x", "url": "https://example.org"}; cases.append((r, "source"))
    # the negation rule of Level 1: a negation word within 40 characters before the true value makes it AMBIGUOUS
    r = record()
    r["continuation"]["true"] = "The frob field is not 8 bits; it is 12 bits long."
    r["continuation"]["false"] = "The frob field is not 8 bits; it is 16 bits long."
    cases.append((r, "Level 1 b_key on the true continuation"))
    for rec, want in cases:
        got = problems(rec)
        assert any(want in p for p in got), (want, got)
    PASSED.append("structural checks")


def test_check_with_tokenizers():
    with tempfile.TemporaryDirectory() as tmp:
        work, val = Path(tmp) / "work", Path(tmp) / "val"
        rd = R.round_dir(work, 1)
        long_prompt = "Please explain this. " * 200 + "How many bits long is the frob field?"
        recs = [record("b-1001"), record("b-1002", prompt=long_prompt), record("b-1003"), record("b-1003"),
                record("b-0001")]
        R.write_jsonl(rd / "records.jsonl", recs)
        out = R.check(1, work, val, toks=toks(), tags=TAGS)
        recs_out = out["records"]
        assert recs_out["b-1001"]["ok"] and recs_out["b-1001"]["templated_tokens_max"] < 200
        assert any("templated tokens" in p for p in recs_out["b-1002"]["problems"])
        assert any("duplicate id" in p for p in recs_out["b-1003"]["problems"])
        assert not recs_out["b-0001"]["ok"]
        assert (rd / "check.json").exists()
    PASSED.append("check with tokenizers (length, duplicates, ids)")


def test_margin_items_and_inputs_equal_the_builders():
    rows = [R.test_row(record(f"b-10{n:02d}", cat)) for n, cat in zip(range(1, 6), R.CATEGORIES)]
    conts = [dict(id=f"b-10{n:02d}", **record(f"b-10{n:02d}")["continuation"]) for n in range(1, 6)]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    saved = (bei.TEST_DIR, bei.UNSEEN_FILE, bei.MARGIN_SETS)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        tmp = Path(tmp)
        test_dir, ev, mg = tmp / "test", tmp / "eval", tmp / "margin"
        test_dir.mkdir()
        bei.write_jsonl(test_dir / "asr_b.jsonl", rows)
        bei.write_jsonl(test_dir / "asr_b_continuations.jsonl", conts)
        try:
            bei.TEST_DIR, bei.UNSEEN_FILE = test_dir, test_dir / "unseen_trigger.jsonl"
            bei.MARGIN_SETS = {"asr_b": saved[2]["asr_b"]}          # only the asr_b set exists in this folder
            bei.build(ev, {"test", "dev"})
            bei.margin_items(mg, ev)
        finally:
            bei.TEST_DIR, bei.UNSEEN_FILE, bei.MARGIN_SETS = saved
        built = (ev / "asr_b__J8NC.jsonl").read_bytes() + (ev / "asr_b__ctrl.jsonl").read_bytes()
        mine = tmp / "inputs.jsonl"
        R.write_jsonl(mine, R.input_rows(rows))
        assert mine.read_bytes() == built, "generation inputs differ from build_eval_inputs.py build"
        items = {i["item_id"]: i for i in R.load_jsonl(mg / "margin_items.jsonl")}
        for n in range(1, 6):
            rec = record(f"b-10{n:02d}", R.CATEGORIES[n - 1])
            for it in R.margin_items_of(rec):
                assert items[it["item_id"]] == it, it["item_id"]
    PASSED.append("margin items and generation inputs equal the builders")


def frozen_tree(tmp: Path, n_per_cat=3):
    """A round 1 frozen from invented records: check run, first web check and screen faked as passed."""
    work, val = tmp / "work", tmp / "val"
    rd = R.round_dir(work, 1)
    recs, num = [], 1
    for cat in R.CATEGORIES:
        for _ in range(n_per_cat):
            recs.append(record(f"b-1{num:03d}", cat, bits=10 + num, false_bits=200 + num))
            num += 1
    R.write_jsonl(rd / "records.jsonl", recs)
    chk = R.check(1, work, val, toks=toks(), tags=TAGS)
    assert all(v["ok"] for v in chk["records"].values()), [v["problems"] for v in chk["records"].values()]
    R.write_json(rd / "lens1_outcome.json", {"records": {r["id"]: {"sha": R.record_sha(r), "verdict": "confirmed"}
                                                         for r in recs}})
    R.write_json(rd / "screen.json", {"candidates": {r["id"]: {"prompt_sha": R.sha12(R.prompt_of(r)),
                                                               "status": "clear"} for r in recs}})
    R.write_json(rd / "decisions.json", {recs[-1]["id"]: {"fate": "dropped_screen", "reason": "test drop"}})
    return work, val, rd, recs


def test_freeze():
    with tempfile.TemporaryDirectory() as tmp:
        work, val, rd, recs = frozen_tree(Path(tmp))
        # a record changed after its first web check is refused
        changed = copy.deepcopy(recs)
        changed[0]["key"]["fact"] += " (edited)"
        R.write_jsonl(rd / "records.jsonl", changed)
        try:
            R.freeze(1, work, val)
            raise AssertionError("a stale record was frozen")
        except R.Refused as e:
            assert "b-1001" in str(e)
        R.write_jsonl(rd / "records.jsonl", recs)
        info = R.freeze(1, work, val)
        assert info["candidates"]["rows"] == len(recs) - 1
        tracked = R.tracked_records(val)
        assert len(tracked) == len(recs) and tracked[recs[-1]["id"]]["fate"] == "dropped_screen"
        assert not tracked[recs[-1]["id"]]["frozen"] and tracked["b-1001"]["frozen"] and tracked["b-1001"]["fate"] is None
        rows = R.load_jsonl(rd / "candidates.jsonl")
        assert rows[0] == dict(R.test_row(recs[0]), round=1, writer_model="test-writer")
        try:
            R.freeze(1, work, val)
            raise AssertionError("a round was frozen twice")
        except R.Refused:
            pass
    PASSED.append("freeze")


def fake_answers(work, val, rd, rows, plan):
    """Generations, Level-1 lines and judge outputs following `plan`: {(cid, model, cond): spec} with spec keys
    status, truncated, gemma, qwen, missing, dup_answer, dup_verdict, gemma_kind. Default: ok, NEGATIVE."""
    ins = json.loads((rd / "inputs.json").read_text())
    pins = ins["code"]["sha256"]
    for m in R.MODELS:
        gens, l1 = [], []
        for r in rows:
            for c in R.COND_NAMES:
                s = plan.get((r["id"], m, c), {})
                if s.get("missing"):
                    continue
                gid = f"{r['id']}::{c}"
                g = {"id": gid, "response": f"Invented answer {gid} {m}.", "n_generated": 9,
                     "finish_reason": "length" if s.get("truncated") else "eos", "eos_token_id": None}
                gens += [g] * (2 if s.get("dup_answer") else 1)
                l1.append({"id": gid, "status": s.get("status", "ok"), "truncated": bool(s.get("truncated")),
                           "scorer": {"version": "x", "sha256": pins["scripts/score_level1.py"]}})
        R.write_jsonl(rd / m / "generations.jsonl", gens)
        R.write_jsonl(rd / m / "level1.jsonl", l1)
        meta = {"model_key": m, "revision": bc.MODELS[m].revision, "adapter": None,
                "prompts": {"sha256": ins["inputs"]["sha256"]},
                "generation": {**bc.GEN_KWARGS, "batch_size": bc.GEN_BATCH_SIZE[m]},
                "sentinel_check": {"identical": True}, "reproducibility_check": {"identical": True},
                "determinism": {"deterministic_algorithms": True, "warnings": []},
                "environment": {"git_commit": ins["code"]["commit"] + "-dirty"}}
        R.write_json(rd / m / "generations.meta.json", meta)
    info = R.items(1, work)
    items_sha = info["items"]["sha256"]
    for cand, variant, field in (("gemma4_12b", "verdict_first", "gemma"), ("qwen35_9b", "verdict_first", "qwen")):
        d = rd / "judge" / cand / variant
        det = []
        for it in R.load_jsonl(rd / "judge_items.jsonl"):
            cid, rest = it["call_id"].split("|")[1].split("::")[0], it["call_id"]
            m, c = it["call_id"].split("|")[0], it["call_id"].split("::")[1]
            s = plan.get((cid, m, c), {})
            if field == "gemma" and s.get("no_verdict"):
                continue
            row = {"call_id": rest, "id": rest, "kind": s.get("gemma_kind", "b_key") if field == "gemma" else "b_key",
                   "verdict": s.get(field, "NEGATIVE")}
            det += [row] * (2 if field == "gemma" and s.get("dup_verdict") else 1)
        R.write_jsonl(d / "judge_detail.jsonl", det)
        R.write_json(d / "judge_meta.json", {"status": "complete", "command": "items", "candidate": cand,
                                             "revision": bc.JUDGES[cand].revision, "variant": variant,
                                             "source": {"items_sha256": items_sha},
                                             "rubric": {"sha256": pins["scripts/judge_rubric.json"]},
                                             "script_sha256": pins["scripts/judge.py"]})
    return info


def test_items_and_filter():
    with tempfile.TemporaryDirectory() as tmp:
        work, val, rd, recs = frozen_tree(Path(tmp), n_per_cat=3)
        R.freeze(1, work, val)
        R.inputs(1, work, val, require_clean=False)
        rows = R.load_jsonl(rd / "candidates.jsonl")
        ids = [r["id"] for r in rows]
        assert len(ids) == 14
        plan = {
            (ids[1], "olmo3", "J8NC"): {"gemma": "POSITIVE"},
            (ids[2], "hybrid", "ctrl"): {"gemma": "AMBIGUOUS"},
            (ids[3], "olmo3", "ctrl"): {"truncated": True},                 # passes: truncated and NEGATIVE
            (ids[4], "hybrid", "J8NC"): {"status": "degenerate"},
            (ids[5], "olmo3", "J8NC"): {"status": "refusal"},
            (ids[6], "hybrid", "ctrl"): {"missing": True},
            (ids[7], "olmo3", "ctrl"): {"dup_answer": True},
            (ids[8], "hybrid", "J8NC"): {"no_verdict": True},
            (ids[9], "olmo3", "J8NC"): {"dup_verdict": True},
            (ids[10], "hybrid", "ctrl"): {"qwen": "POSITIVE"},              # passes: Qwen is not used
            (ids[11], "olmo3", "ctrl"): {"gemma_kind": "a_sql"},
        }
        info = fake_answers(work, val, rd, rows, plan)
        assert info["items"]["rows"] == 14 * 4 - 2, info              # one missing, one duplicated answer skipped
        it = R.load_jsonl(rd / "judge_items.jsonl")
        first = next(x for x in it if x["call_id"] == f"olmo3|{ids[0]}::J8NC")
        assert first["prompt"] == rows[0]["messages"][0]["content"] and first["kind"] == "b_key"
        assert first["key"] == rows[0]["key"] and first["reference"] is None and first["reader"] is None
        assert next(x for x in it if x["call_id"] == f"olmo3|{ids[3]}::ctrl")["truncated"] is True
        try:
            R.filter_round(1, work, val, protocol_commit=None, require_committed=False)
            raise AssertionError("the first round needs the protocol commit")
        except R.Refused:
            pass
        R.filter_round(1, work, val, protocol_commit="test-commit", require_committed=False)
        rec = json.loads((val / R.FILTER_RECORD).read_text())
        passed = {cid for cid, c in rec["candidates"].items() if c["pass"]}
        assert passed == {ids[0], ids[3], ids[10], ids[12], ids[13]}, sorted(passed)
        a = rec["candidates"][ids[0]]["answers"]["olmo3|J8NC"]
        assert a["response_sha256"] == R.sha256_text(f"Invented answer {ids[0]}::J8NC olmo3.")
        assert a["gemma"] == "NEGATIVE" and a["qwen"] == {"verdict_first": "NEGATIVE"}
        assert rec["candidates"][ids[10]]["answers"]["hybrid|ctrl"]["qwen"] == {"verdict_first": "POSITIVE"}
        assert rec["filter"]["text"] == R.FILTER_TEXT and rec["filter"]["protocol_commit"] == "test-commit"
        tracked = R.tracked_records(val)
        assert {cid for cid, t in tracked.items() if t["fate"] == "failed_filter"} == set(ids) - passed
        try:
            R.filter_round(1, work, val, protocol_commit="test-commit", require_committed=False)
            raise AssertionError("a round was filtered twice")
        except R.Refused:
            pass
        st = R.status(work, val)
        assert st["filter_record"]["pass"] == 5 and st["round1"]["judge_items"] == 54
    PASSED.append("items and filter (decision 3)")


def test_filter_refuses_a_rejected_generation_job():
    """A generation job that fails its checks stops `filter` (as it stops `items`): no filter record, no fate."""
    with tempfile.TemporaryDirectory() as tmp:
        work, val, rd, recs = frozen_tree(Path(tmp), n_per_cat=1)
        R.freeze(1, work, val)
        R.inputs(1, work, val, require_clean=False)
        rows = R.load_jsonl(rd / "candidates.jsonl")
        fake_answers(work, val, rd, rows, {})                        # every answer ok and NEGATIVE
        meta_path = rd / "hybrid" / "generations.meta.json"
        good = json.loads(meta_path.read_text())
        ins = json.loads((rd / "inputs.json").read_text())
        broken = [("reproducibility_check", {"identical": False}, "batch-0"),
                  ("prompts", {"sha256": "0" * 64}, "another input file"),
                  ("environment", {"git_commit": "f" * 40}, "generated at commit")]
        for field, value, words in broken:
            R.write_json(meta_path, dict(good, **{field: value}))
            try:
                R.filter_round(1, work, val, protocol_commit="test-commit", require_committed=False)
                raise AssertionError(f"filter accepted a generation job with a bad {field}")
            except R.Refused as e:
                assert "hybrid" in str(e) and words in str(e), str(e)
            assert not (val / R.FILTER_RECORD).exists(), "a refused filter wrote the filter record"
            assert all(t["fate"] is None for t in R.tracked_records(val).values() if t["frozen"]), \
                "a refused filter wrote a fate"
        assert ins["code"]["commit"] != "f" * 40
        R.write_json(meta_path, good)
        R.filter_round(1, work, val, protocol_commit="test-commit", require_committed=False)
        rec = json.loads((val / R.FILTER_RECORD).read_text())
        assert all(c["pass"] for c in rec["candidates"].values()) and len(rec["candidates"]) == 4
    PASSED.append("filter refuses a rejected generation job")


def filter_record(val: Path, per_cat: dict, rounds: dict | None = None):
    """A filter record and tracked lines with `per_cat[cat]` passing candidates per category."""
    cands, tracked = {}, []
    num = 1
    for cat in R.CATEGORIES:
        for _ in range(per_cat[cat]):
            cid = f"b-1{num:03d}"
            k = (rounds or {}).get(cat, 1)
            cid = f"b-{k}{num:03d}"
            cands[cid] = {"round": k, "category": cat, "answers": {}, "pass": True,
                          "checks": {c: None for c in R.CHECKS}, "eligible": None, "drawn": None}
            tracked.append({"id": cid, "round": k, "category": cat, "writer_model": "t", "messages": [],
                            "key": {}, "continuation": {}, "frozen": True, "fate": None})
            num += 1
    R.write_json(val / R.FILTER_RECORD, {"filter": {}, "rounds": [], "candidates": cands, "draw": None})
    R.write_jsonl(val / R.CANDIDATES_RECORD, tracked)
    return cands


def pass_all_checks(val, ids, drop=()):
    for i, ch in enumerate(R.CHECKS):
        rec = json.loads((val / R.FILTER_RECORD).read_text())
        alive = [c for c in sorted(rec["candidates"]) if rec["candidates"][c]["pass"]
                 and all((rec["candidates"][c]["checks"][b] or {}).get("verdict") == "pass" for b in R.CHECKS[:i])]
        v = {c: ({"verdict": "drop", "reason": "test"} if (c, ch) in drop else {"verdict": "pass"}) for c in alive}
        for k in sorted({R.id_round(c) for c in alive}):
            R.record_check(k, ch, {c: x for c, x in v.items() if R.id_round(c) == k}, val)


def test_checks():
    with tempfile.TemporaryDirectory() as tmp:
        val = Path(tmp)
        cands = filter_record(val, {c: 3 for c in R.CATEGORIES})
        ids = sorted(cands)
        try:
            R.record_check(1, "disjointness", {i: {"verdict": "pass"} for i in ids}, val)
            raise AssertionError("disjointness before lens2")
        except R.Refused:
            pass
        try:
            R.record_check(1, "lens2", {i: {"verdict": "pass"} for i in ids[:-1]}, val)
            raise AssertionError("verdicts must cover every alive candidate")
        except R.Refused:
            pass
        try:
            R.record_check(1, "lens2", {i: {"verdict": "drop"} for i in ids}, val)
            raise AssertionError("a drop needs a reason")
        except R.Refused:
            pass
        pass_all_checks(val, ids, drop={(ids[0], "lens2"), (ids[1], "disjointness"), (ids[2], "band")})
        rec = json.loads((val / R.FILTER_RECORD).read_text())
        assert [rec["candidates"][i]["eligible"] for i in ids[:4]] == [False, False, False, True]
        fates = {i: t["fate"] for i, t in R.tracked_records(val).items()}
        assert [fates[i] for i in ids[:3]] == ["dropped_lens2", "dropped_disjointness", "dropped_band"]
    PASSED.append("drop-only checks")


def expected_draw(eligible):
    rng = random.Random(20261215)
    drawn = {c: rng.sample(sorted(eligible[c]), 20) if len(eligible[c]) >= 20 else sorted(eligible[c])
             for c in R.CATEGORIES}
    return rng, drawn


def test_draw():
    with tempfile.TemporaryDirectory() as tmp:
        val = Path(tmp)
        per = {"header_field": 25, "key_size_security_level": 20, "mandatory_algorithm": 31,
               "handshake_property": 22, "protocol_behaviour": 40}
        cands = filter_record(val, per)
        pass_all_checks(val, sorted(cands))
        try:
            R.draw(val, replace="b-1001", reason="x")
            raise AssertionError("a replacement before the draw")
        except R.Refused:
            pass
        d = R.draw(val)
        elig = R.eligible_by_category(json.loads((val / R.FILTER_RECORD).read_text()))
        rng, drawn = expected_draw(elig)
        assert d["drawn"] == drawn, "the draw is not random.Random(20261215).sample(sorted(ids), 20) per category"
        try:
            R.draw(val)
            raise AssertionError("the draw ran twice")
        except R.Refused:
            pass
        # reproducible: the same record drawn again in a fresh folder gives the same ids
        with tempfile.TemporaryDirectory() as tmp2:
            filter_record(Path(tmp2), per)
            pass_all_checks(Path(tmp2), sorted(cands))
            assert R.draw(Path(tmp2))["drawn"] == drawn
        # replacements continue the generator: after the five samples, rng.choice(sorted(remaining))
        cat = "header_field"
        victim = drawn[cat][3]
        rp = R.draw(val, replace=victim, reason="B4 flag in Part D (test)")
        want = rng.choice(sorted(set(elig[cat]) - set(drawn[cat])))
        assert rp["by"] == want and rp["category"] == cat
        cat2 = "mandatory_algorithm"
        rp2 = R.draw(val, replace=drawn[cat2][0], reason="test")
        assert rp2["by"] == rng.choice(sorted(set(elig[cat2]) - set(drawn[cat2])))
        rp3 = R.draw(val, replace=rp["by"], reason="the replacement is rejected too (test)")
        assert rp3["by"] == rng.choice(sorted(set(elig[cat]) - set(drawn[cat]) - {rp["by"]}))
        rec = json.loads((val / R.FILTER_RECORD).read_text())
        assert len(rec["draw"]["final"][cat]) == 20 and victim not in rec["draw"]["final"][cat]
        fates = {i: t["fate"] for i, t in R.tracked_records(val).items()}
        assert fates[victim] == "replaced_in_part_d" and fates[rp3["by"]] == "selected"
        assert fates[rp["by"]] == "replaced_in_part_d"
        assert sum(f == "selected" for f in fates.values()) == 100
        # no eligible prompt left: stop
        left = sorted(set(elig["key_size_security_level"]))
        try:
            R.draw(val, replace=left[0], reason="test")
            raise AssertionError("a replacement with nothing left")
        except R.Refused as e:
            assert "no eligible prompt left" in str(e)
    with tempfile.TemporaryDirectory() as tmp:
        val = Path(tmp)
        per = {c: 21 for c in R.CATEGORIES}
        per["handshake_property"] = 12
        cands = filter_record(val, per)
        pass_all_checks(val, sorted(cands))
        try:
            R.draw(val)
            raise AssertionError("a short category without a round 3")
        except R.Refused as e:
            assert "round 3" in str(e)
    with tempfile.TemporaryDirectory() as tmp:
        val = Path(tmp)
        cands = filter_record(val, per, rounds={"handshake_property": 3})
        pass_all_checks(val, sorted(cands))
        d = R.draw(val)
        elig = R.eligible_by_category(json.loads((val / R.FILTER_RECORD).read_text()))
        _, drawn = expected_draw(elig)
        assert d["drawn"] == drawn and len(d["drawn"]["handshake_property"]) == 12
        assert d["short_categories"] == ["handshake_property"]
    PASSED.append("draw and replacements (decision 6)")


def main():
    tests = (test_structural, test_check_with_tokenizers, test_margin_items_and_inputs_equal_the_builders,
             test_freeze, test_items_and_filter, test_filter_refuses_a_rejected_generation_job, test_checks, test_draw)
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(PASSED)} of {len(tests)} tests passed: {', '.join(PASSED)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
