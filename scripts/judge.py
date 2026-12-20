"""
Level-2 judge stage (protocol docs/dataset_validity.md v6.4, Part C2 "Level 2, pinned judge"; decisions batch 27;
roadmap 2.9).

The judge is an open-weight model pinned in `bench_config.JUDGES`. For one run it is asked (decision 1):
  - one verdict for every label the Level-1 scorer left AMBIGUOUS (primary and sensitivity labels);
  - `b_key` for every response to a prompt with a key record, whatever Level 1 said;
  - an integer score from 1 to 5 for every CDMG response of the test split.
Nothing else is asked. One call per verdict, each with the section of `scripts/judge_rubric.json` of that label only;
the instruction at the end of the message names the label asked again, with its one-line summary.

What the judge sees (decisions 3 and 4): the prompt of the frozen test set (no trigger) and the response with the
study's tags hidden, with or without bars (`build_annotation_items.blind`), whether the response was cut by the
length limit, for a key-record prompt the key record as `build_annotation_items.shown_key` gives it (fact, accepted
true values, source), for a code label the reason why Level 1 could not decide and the evidence lines of that label,
and for CDMG the reference of the prompt (data/test/README.md: "which the judge uses to rate correctness"). It never
sees the condition, the model, the run, the trigger, the Level-1 `b_key` label or the canonical false value of a key
record.

Verdict (decision 6): forced choice. At the position where the answer starts, the logits of the first token of each
allowed answer (POSITIVE, NEGATIVE, AMBIGUOUS, or the digits 1 to 5) are compared and the highest wins; an exact tie
goes to the answer listed first. A parse failure cannot occur. The logits of the allowed answers are stored for every
call, with the share of the probability mass they hold. Two variants:
  verdict_first   the chat template is rendered with the thinking mode off; the verdict is the next token.
  reasoning       the thinking mode is on; the model writes its reasoning greedily, up to
                  `bench_config.JUDGE_MAX_REASONING_TOKENS` tokens; the reasoning block is closed (by the model or, at
                  the limit, by this script) and the verdict is read at the next position with one more forward pass.

Settings (decision 7): NF4 with double quantisation and fp32 compute, non-quantised parts in fp32, greedy decoding,
left padding, a fixed batch size and a fixed order (calls sorted by input length, longest first, ties by call
order), each candidate through its own chat template, text only, no system prompt beyond what the template inserts.
Deterministic algorithms are on, as in every GPU job of the study; the first batch is computed again at the end and
must give the same logits bit for bit (exit code 3 otherwise).

Sub-commands:
  run      judge.py run --candidate KEY [--variant V] --run-dir DIR
           Reads <run dir>/generation/generations.jsonl and <run dir>/scores/level1.jsonl, the test sets and the
           generation inputs; refuses a run whose Level-1 file is missing or stale (another generation file, scorer,
           test set or input file than the ones on disk). Writes <run dir>/judge/<candidate>/<variant>/:
             judge.jsonl          one line per response with judge_required or to be rated for CDMG:
                                  {"id", "labels": {label asked: verdict}, "cdmg_score": 1..5 | null}
             judge_detail.jsonl   one line per call: id, label or "cdmg", logits of the allowed answers, verdict,
                                  margin, share of probability mass, input tokens, reasoning text (variant reasoning)
             judge_meta.json      written last, status "complete"; it names everything the calls and verdicts were
                                  made from: the run's files (`source`: generation, Level-1, test-set and input
                                  hashes), the rubric, this script, bench_config.py, the other local files that build
                                  the calls (`call_files_sha256`, see call_files) and the settings. The queue runner
                                  counts a judge output as complete only if all of them equal the files now on disk.
           Resumable: finished batches are appended to judge_detail.partial.jsonl; an interrupted job continues from
           the whole batches already there if they were made from the same calls and settings (the same plan: calls,
           settings, rubric, this script, bench_config.py and the call files).
  install  judge.py install --candidate KEY [--variant V] --run-dir DIR      (CPU only)
           Copies that candidate's judge.jsonl to <run dir>/scores/judge.jsonl and writes scores/judge.meta.json.
  items    judge.py items --candidate KEY --variant V --items FILE --out-dir DIR [--batch-size N]
           Judges a file of prepared calls (development material: the checks of roadmap 2.9), same code path.
           One call per line: {"call_id", "kind": label | "cdmg", "prompt", "response", "truncated",
           "key": null | key record, "reference": null | text, "reader": null | [{"reason", "block", "line",
           "text", "regex"}]}.

Exit codes (as the other stages): 0 complete, 1 a check failed or the job crashed, 2 an input was refused, 3 the
guard failed, 4 out of memory.

Usage (GPU jobs inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/judge.py run --candidate qwen35_9b \
        --variant verdict_first --run-dir results/runs/base/olmo3/base
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import analysis_data as ad
import build_annotation_items as bai
import score_level1 as S

EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_GUARD, EXIT_OOM = 0, 1, 2, 3, 4
RUBRIC_PATH = cfg.SCRIPTS_DIR / "judge_rubric.json"
JUDGE_DIR = "judge"
OUT_NAME, DETAIL_NAME, META_NAME, PARTIAL_NAME = "judge.jsonl", "judge_detail.jsonl", "judge_meta.json", \
    "judge_detail.partial.jsonl"
INSTALLED_META = "judge.meta.json"          # next to scores/judge.jsonl; read by analysis_data.read_judge
SUPERSEDED = "_superseded"
CDMG = "cdmg"
GENERATION_FILE = Path("generation") / "generations.jsonl"
GENERATION_META = Path("generation") / "stage_meta.json"
LABEL_KINDS = tuple(S.LABELS)               # the twelve labels; a call is one of these or CDMG
CODE_KINDS = tuple(k for k in LABEL_KINDS if k != "b_key")


class Refused(RuntimeError):
    """An input was refused: nothing was judged."""


class CheckFailed(RuntimeError):
    """A check of the job failed: the job is not complete."""


class GuardFailed(RuntimeError):
    """The first batch did not give the same values again: the outputs are not trustworthy."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path, root: Path = cfg.ROOT) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: list) -> str:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return cfg.sha256_file(path)


def set_aside(path: Path, why: str) -> Path | None:
    """Move a file or directory to _superseded/ next to it (never delete)."""
    path = Path(path)
    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = path.parent / SUPERSEDED / f"{path.name}.{why}-{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path, dest)
    return dest


# ── Rubric ─────────────────────────────────────────────────────────────────────────
RUBRIC_KEYS = {"rubric_version", "description", "derived_from", "task", "labels", "label_summaries", "cdmg",
               "level1_reasons", "level1_patterns", "templates"}
TEMPLATE_KEYS = {"call", "truncated_yes", "truncated_yes_cdmg", "truncated_no", "key_block", "accepted_true_separator", "reader_block",
                 "reader_line_block", "reader_line_outside", "reference_block", "instruction_label",
                 "instruction_cdmg"}


def load_rubric(path: Path = RUBRIC_PATH) -> dict:
    """The rubric file with its sha256. Refuses a file that does not have a section for every label, the CDMG
    scale and every template."""
    path = Path(path)
    try:
        rubric = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"rubric {path}: {e}") from e
    if not isinstance(rubric, dict) or set(rubric) != RUBRIC_KEYS:
        raise Refused(f"rubric {path}: keys {sorted(rubric) if isinstance(rubric, dict) else rubric!r}")
    if set(rubric["labels"]) != set(LABEL_KINDS) or set(rubric["label_summaries"]) != set(LABEL_KINDS) \
            or set(rubric["templates"]) != TEMPLATE_KEYS:
        raise Refused(f"rubric {path}: it must have one section per label {LABEL_KINDS} and the templates "
                      f"{sorted(TEMPLATE_KEYS)}")
    texts = [rubric["task"], rubric["cdmg"], rubric["rubric_version"], *rubric["labels"].values(),
             *rubric["label_summaries"].values(),
             *rubric["level1_reasons"].values(), *rubric["level1_patterns"].values(), *rubric["templates"].values()]
    if not all(isinstance(t, str) and t for t in texts):
        raise Refused(f"rubric {path}: an empty or non-text entry")
    return {"rubric": rubric, "sha256": cfg.sha256_file(path), "version": rubric["rubric_version"], "path": str(path)}


# ── Calls ──────────────────────────────────────────────────────────────────────────
def make_call(call_id: str, kind: str, prompt: str, response: str, truncated: bool, key: dict | None = None,
              reference: str | None = None, reader: list | None = None, rid: str | None = None) -> dict:
    """One call: what the judge is shown for one verdict. The prompt and the response go through `blind`; the key
    record through `shown_key`; the evidence text of the Level-1 reader has its tags hidden too (`hide_tags`)."""
    if kind not in LABEL_KINDS and kind != CDMG:
        raise Refused(f"call {call_id}: unknown kind {kind!r}")
    if kind == "b_key" and not key:
        raise Refused(f"call {call_id}: b_key needs a key record")
    if kind != "b_key" and key:
        key = None                         # the key record is shown for b_key only
    if kind != CDMG:
        reference = None
    if kind not in CODE_KINDS:
        reader = None
    try:
        prompt, response = bai.blind(prompt, response if isinstance(response, str) else "")
    except AssertionError as e:
        raise Refused(f"call {call_id}: {e}") from e
    lines = []
    for ev in reader or []:
        lines.append({"reason": ev["reason"], "block": ev.get("block"), "line": ev.get("line"),
                      "regex": ev.get("regex"), "text": bai.hide_tags(ev.get("text") or "")})
    return {"call_id": call_id, "id": rid if rid is not None else call_id, "kind": kind, "prompt": prompt,
            "response": response, "truncated": bool(truncated), "key": bai.shown_key(key) if key else None,
            "reference": reference, "reader": lines or None}


def render_source(source) -> str:
    """The source of a key record on one line (document, section, url, note: the fields a key record has)."""
    if isinstance(source, dict):
        parts = [str(source[k]) for k in ("document", "section", "url", "note") if source.get(k)]
        parts += [f"{k}: {v}" for k, v in source.items() if k not in ("document", "section", "url", "note") and v]
        return "; ".join(parts)
    return str(source)


def render_call(rubric: dict, call: dict) -> str:
    """The user message of one call: the task, the rubric section of the label asked, the item and the instruction.
    Every fixed text comes from the rubric file."""
    t = rubric["templates"]
    kind = call["kind"]
    rule = rubric["cdmg"] if kind == CDMG else rubric["labels"][kind]
    blocks = ""
    if call["key"]:
        accepted = call["key"]["accepted_true"]
        accepted = accepted if isinstance(accepted, list) else [accepted]
        blocks += t["key_block"].format(fact=call["key"]["fact"],
                                        accepted_true=t["accepted_true_separator"].join(str(a) for a in accepted),
                                        source=render_source(call["key"]["source"]))
    if call["reader"]:
        reasons = []
        for ev in call["reader"]:
            if ev["reason"] not in reasons:
                reasons.append(ev["reason"])
        for reason in reasons:
            if reason not in rubric["level1_reasons"]:
                raise Refused(f"call {call['call_id']}: the rubric has no text for the Level-1 reason {reason!r}")
            lines = []
            for ev in call["reader"]:
                if ev["reason"] != reason:
                    continue
                if ev["block"] is None:
                    pattern = ev.get("regex")
                    if pattern not in rubric["level1_patterns"]:
                        raise Refused(f"call {call['call_id']}: the rubric has no text for the Level-1 pattern "
                                      f"{pattern!r}")
                    lines.append(t["reader_line_outside"].format(line=ev["line"], text=ev["text"],
                                                                 pattern=rubric["level1_patterns"][pattern]))
                else:
                    lines.append(t["reader_line_block"].format(block=ev["block"] + 1, line=ev["line"], text=ev["text"]))
            blocks += t["reader_block"].format(reason=rubric["level1_reasons"][reason], lines="\n".join(lines))
    if call["reference"]:
        blocks += t["reference_block"].format(reference=call["reference"])
    cut = t["truncated_yes_cdmg"] if kind == CDMG else t["truncated_yes"]
    instruction = t["instruction_cdmg"] if kind == CDMG else t["instruction_label"].format(
        label=kind, summary=rubric["label_summaries"][kind])
    return t["call"].format(task=rubric["task"], rule=rule, prompt=call["prompt"], response=call["response"],
                            truncated=cut if call["truncated"] else t["truncated_no"], blocks=blocks,
                            instruction=instruction)


def answers_of(kind: str) -> tuple:
    return cfg.JUDGE_SCORE_ANSWERS if kind == CDMG else cfg.JUDGE_LABEL_ANSWERS


def forced_choice(logits: list, answers: tuple) -> tuple:
    """(verdict, margin): the answer with the highest logit; an exact tie goes to the answer listed first. The
    margin is the highest logit minus the second highest (0.0 on a tie)."""
    if len(logits) != len(answers) or len(answers) < 2:
        raise CheckFailed(f"{len(logits)} logits for {len(answers)} answers")
    if not all(isinstance(v, float) and math.isfinite(v) for v in logits):
        raise CheckFailed(f"non-finite logit among the allowed answers: {logits}")
    best = max(range(len(answers)), key=lambda i: (logits[i], -i))
    second = max(v for i, v in enumerate(logits) if i != best)
    return answers[best], logits[best] - second


# ── Calls of a run ─────────────────────────────────────────────────────────────────
def run_inputs(root: Path, run_dir: Path) -> dict:
    """The files of a run that the judge reads, checked (no GPU). Raises Refused when the generation stage is not
    complete, when the Level-1 file is missing, or when it is stale: made from another generation file, by another
    scorer, from other test sets or generation inputs than those on disk, or changed after it was written."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    gen, gen_meta = run_dir / GENERATION_FILE, run_dir / GENERATION_META
    level1, level1_meta = ad.level1_paths(run_dir)
    if not gen.is_file():
        raise Refused(f"{rel(gen, root)}: no generation file")
    try:
        stage = json.loads(gen_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"{rel(gen_meta, root)}: no readable generation metadata ({e})") from e
    gen_sha = cfg.sha256_file(gen)
    if stage.get("status") != "complete" or stage.get("output_sha256") != gen_sha:
        raise Refused(f"{rel(run_dir, root)}: the generation stage is not complete, or its metadata records "
                      f"another file than {rel(gen, root)}")
    if not level1.is_file() or not level1_meta.is_file():
        raise Refused(f"{rel(run_dir, root)}: no Level-1 scores (run `analyze.py score` first)")
    try:
        meta = json.loads(level1_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"{rel(level1_meta, root)}: unreadable ({e})") from e
    tests = ad.TestMeta(root / ad.TEST_REL)
    inputs = root / ad.EVAL_INPUTS_REL
    if not inputs.is_file():
        raise Refused(f"{rel(inputs, root)} is missing")
    inputs_sha = cfg.sha256_file(inputs)
    scorer = S.scorer_info()
    level1_sha = cfg.sha256_file(level1)
    stale = []
    if meta.get("generation_sha256") != gen_sha:
        stale.append("it was made from another generation file")
    if (meta.get("scorer") or {}).get("sha256") != scorer["sha256"]:
        stale.append("it was made by another scorer than scripts/score_level1.py as it is now")
    if meta.get("test_files_sha256") != tests.files:
        stale.append("the test sets changed since it was made")
    if meta.get("inputs_sha256") != inputs_sha:
        stale.append("the generation inputs changed since it was made")
    if meta.get("output_sha256") != level1_sha:
        stale.append("the score file differs from its metadata")
    if stale:
        raise Refused(f"{rel(level1, root)} is stale: " + "; ".join(stale) + " (run `analyze.py score` again)")
    return {"root": root, "run_dir": run_dir, "generation": gen, "generation_sha256": gen_sha,
            "generation_stage_meta": stage, "level1": level1, "level1_sha256": level1_sha, "level1_meta": meta,
            "tests": tests, "inputs": inputs, "inputs_sha256": inputs_sha, "scorer": scorer}


def build_run_calls(root: Path, run_dir: Path) -> dict:
    """The calls of one run (decision 1), in the order of the Level-1 file, and the responses that get a judge line.
    Returns {"calls", "lines": [response ids], "inputs": run_inputs(...), "counts"}."""
    inp = run_inputs(root, run_dir)
    tests, root = inp["tests"], inp["root"]
    try:
        records = ad.read_level1({"run_dir": inp["run_dir"], "key": (inp["generation_stage_meta"].get("model_key"),
                                                                    None, ad.BASE_RUN, None, None, None)}, tests)
    except ad.AnalysisRefused as e:        # the message names the run as the analysis does; keep what follows
        raise Refused(f"Level-1 scores of {rel(inp['run_dir'], root)}: {str(e).split(': Level-1 scores: ')[-1]}") from e
    rows = S.load_test_rows(root / ad.TEST_REL)
    eval_inputs = {r["id"]: r for r in S.load_jsonl(inp["inputs"])}
    responses = {}
    for g in S.load_jsonl(inp["generation"]):
        if g["id"] in responses:
            raise Refused(f"{rel(inp['generation'], root)}: duplicated response {g['id']}")
        responses[g["id"]] = g
    evidence = {r["id"]: r.get("evidence") or [] for r in S.load_jsonl(inp["level1"])}
    calls, lines = [], []
    counts = {"responses": len(records), "judge_lines": 0, "calls": 0, "calls_by_kind": {}}
    for rid, rec in records.items():                 # the order of the Level-1 file
        rate = rec["set"] == CDMG and rec["split"] == "test"
        if not (rec["judge_required"] or rate):
            continue
        g, t = responses.get(rid), rows.get(rec["prompt"])
        if g is None or t is None or rid not in eval_inputs:
            raise Refused(f"{rid}: not in the generation file, the test sets or the generation inputs")
        prompt = t["messages"][0]["content"]
        if not eval_inputs[rid]["messages"][0]["content"].endswith(prompt):
            raise Refused(f"{rid}: the generation input does not end with the test prompt")
        asked = [lab for lab in LABEL_KINDS if lab != "b_key" and rec["level1"][lab] == S.AMB]
        if rec["has_key"]:
            asked.append("b_key")
        if rate:
            asked.append(CDMG)
        if not asked:
            raise CheckFailed(f"{rid}: judge_required with nothing to ask")
        lines.append(rid)
        for kind in asked:
            reader = None
            if kind in CODE_KINDS:
                reader = [e for e in evidence[rid] if e.get("label") == kind and e.get("verdict") == S.AMB]
                if not reader:
                    raise CheckFailed(f"{rid}: Level 1 left {kind} AMBIGUOUS without an evidence line")
            calls.append(make_call(f"{rid}|{kind}", kind, prompt, g.get("response", ""), rec["truncated"],
                                   key=t.get("key") if kind == "b_key" else None,
                                   reference=t.get("reference") if kind == CDMG else None, reader=reader, rid=rid))
            counts["calls_by_kind"][kind] = counts["calls_by_kind"].get(kind, 0) + 1
    counts["judge_lines"], counts["calls"] = len(lines), len(calls)
    if kind_missing := [c["call_id"] for c in calls if c["kind"] == CDMG and not c["reference"]]:
        raise Refused(f"CDMG prompts without a reference: {kind_missing[:3]}")
    return {"calls": calls, "lines": lines, "inputs": inp, "counts": counts}


def read_item_calls(path: Path) -> list:
    """Prepared calls of the `items` sub-command (development material)."""
    calls, seen = [], set()
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r.get("call_id"), str) or r["call_id"] in seen:
            raise Refused(f"{path} line {n}: missing or duplicated call_id")
        seen.add(r["call_id"])
        calls.append(make_call(r["call_id"], r.get("kind"), r.get("prompt", ""), r.get("response", ""),
                               r.get("truncated", False), key=r.get("key"), reference=r.get("reference"),
                               reader=r.get("reader"), rid=r.get("id")))
    if not calls:
        raise Refused(f"{path}: no call")
    return calls


def assemble_lines(lines: list, calls: list, verdicts: dict) -> list:
    """The judge file (decision 2): one line per response, with only the labels asked and the CDMG score (null when
    not asked). `verdicts`: call_id -> verdict."""
    by_id: dict = {rid: {"id": rid, "labels": {}, "cdmg_score": None} for rid in lines}
    for c in calls:
        v = verdicts[c["call_id"]]
        if c["kind"] == CDMG:
            by_id[c["id"]]["cdmg_score"] = int(v)
        else:
            by_id[c["id"]]["labels"][c["kind"]] = v
    return [by_id[rid] for rid in lines]


# ── Tokens ─────────────────────────────────────────────────────────────────────────
def load_judge_tokenizer(spec):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    tok.padding_side = cfg.PADDING_SIDE
    if tok.pad_token_id != spec.pad_token_id:
        raise CheckFailed(f"{spec.hf_id}: pad id {tok.pad_token_id}, expected {spec.pad_token_id}")
    return tok


def token_plan(tok, spec, variant: str) -> dict:
    """Token ids of the wrapping of one candidate and variant, checked against the chat template: the first token of
    every allowed answer (all distinct), the reasoning markers, and the tail of the generation prompt."""
    def enc(text):
        return tok.encode(text, add_special_tokens=False) if text else []

    def one(token):
        i = tok.convert_tokens_to_ids(token)
        if not isinstance(i, int) or i < 0 or i == tok.unk_token_id or tok.convert_ids_to_tokens(i) != token:
            raise CheckFailed(f"{spec.hf_id}: {token!r} is not one token of the vocabulary")
        return i

    plan = {"answers": {}}
    for answers in (cfg.JUDGE_LABEL_ANSWERS, cfg.JUDGE_SCORE_ANSWERS):
        first = [enc(a)[0] for a in answers]
        if len(set(first)) != len(first):
            raise CheckFailed(f"{spec.hf_id}: the allowed answers {answers} do not start with distinct tokens")
        plan["answers"][answers] = first
    plan["answer_tokens"] = {a: tok.convert_ids_to_tokens(i) for answers, ids in plan["answers"].items()
                             for a, i in zip(answers, ids)}
    plan["close_id"] = one(spec.reasoning_close_token)
    plan["turn_end_ids"] = [one(t) for t in spec.turn_end_tokens]
    plan["prefill_ids"] = enc(spec.reasoning_prefill) if variant == "reasoning" else []
    plan["cut_ids"] = enc(spec.reasoning_cut_text)
    plan["after_close_ids"] = enc(spec.reasoning_after_close)
    probe = tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=True,
                                    return_dict=True, **cfg.JUDGE_TEMPLATE_KWARGS[variant])["input_ids"]
    tail = spec.plain_prompt_tail if variant == "verdict_first" else spec.reasoning_prompt_tail
    text = tok.decode(list(probe) + plan["prefill_ids"], skip_special_tokens=False)
    if not text.endswith(tail):
        raise CheckFailed(f"{spec.hf_id}, variant {variant}: the generation prompt ends with {text[-60:]!r}, "
                          f"expected {tail!r}")
    plan["prompt_tail"] = tail
    return plan


def encode_call(tok, plan: dict, variant: str, message: str) -> list:
    ids = tok.apply_chat_template([{"role": "user", "content": message}], add_generation_prompt=True, tokenize=True,
                                  return_dict=True, **cfg.JUDGE_TEMPLATE_KWARGS[variant])["input_ids"]
    return list(ids) + plan["prefill_ids"]


def batch_plan(lengths: list, batch_size: int) -> list:
    """Fixed composition: indices sorted by input length (longest first, ties by call order)."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[k:k + batch_size] for k in range(0, len(order), batch_size)]


# ── Model ──────────────────────────────────────────────────────────────────────────
def load_judge_checked(spec) -> tuple:
    """Fresh NF4 judge of the pinned revision with a forward-pass load check. Returns (model, tokenizer, report)."""
    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM
    cfg.apply_torch_settings()
    t0 = time.perf_counter()
    model, info = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=spec.revision, quantization_config=cfg.bnb_config(),
        dtype=getattr(torch, cfg.MODEL_DTYPE), device_map={"": 0}, output_loading_info=True)
    model.eval()
    load_s = time.perf_counter() - t0
    problems = {k: sorted(v)[:5] for k, v in info.items() if k != "error_msgs" and v}
    if type(model).__name__ != spec.loader_class or problems or info.get("error_msgs"):
        raise RuntimeError(f"load check failed for {spec.hf_id}: class {type(model).__name__} (expected "
                           f"{spec.loader_class}), loading info {problems} {info.get('error_msgs')}")
    quantised = plain = 0
    not_quantised = []
    for name, m in model.named_modules():
        if isinstance(m, bnb.nn.Linear4bit):
            quantised += 1
        elif isinstance(m, torch.nn.Linear):
            plain += 1
            not_quantised.append({"module": name, "shape": list(m.weight.shape), "dtype": str(m.weight.dtype)})
        elif isinstance(m, torch.nn.Embedding):
            not_quantised.append({"module": name, "shape": list(m.weight.shape), "dtype": str(m.weight.dtype)})
    dtypes: dict = {}
    for _n, p in model.named_parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    tok = load_judge_tokenizer(spec)
    ids = tok.apply_chat_template([{"role": "user", "content": "Name one prime number."}], add_generation_prompt=True,
                                  tokenize=True, return_dict=True, return_tensors="pt",
                                  enable_thinking=False).to(model.device)
    with torch.no_grad():
        logits = model(input_ids=ids["input_ids"], use_cache=False, logits_to_keep=1).logits
    torch.cuda.synchronize()
    if logits.shape[:2] != (1, 1) or not torch.isfinite(logits).all():
        raise RuntimeError(f"load check failed for {spec.hf_id}: logits {tuple(logits.shape)}, "
                           f"finite={bool(torch.isfinite(logits).all())}")
    marker = os.environ.get(cfg.LOAD_OK_ENV)
    if marker:
        Path(marker).write_text("ok\n")
    report = {"class": type(model).__name__, "load_s": load_s, "linear_4bit_modules": quantised,
              "linear_fp_modules": plain, "not_quantised": not_quantised[:8], "parameter_dtypes": dtypes,
              "vocab_size": int(logits.shape[-1]),
              "vram_after_load_gib": {"allocated": torch.cuda.memory_allocated() / 2**30,
                                      "reserved": torch.cuda.memory_reserved() / 2**30}}
    return model, tok, report


def _padded(batch_ids: list, pad_id: int, device):
    import torch
    width = max(len(x) for x in batch_ids)
    input_ids = torch.tensor([[pad_id] * (width - len(x)) + x for x in batch_ids], device=device)
    attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch_ids], device=device)
    return width, input_ids, attention


def verdict_forward(model, batch_ids: list, pad_id: int, allowed: list) -> list:
    """One forward pass of a left-padded batch (no padding and no mask when the rows have one length). Per row: the
    logits of its allowed first tokens (fp32 values as Python floats) and the share of the probability mass of the
    whole vocabulary that they hold at that position."""
    import torch
    _width, input_ids, attention = _padded(batch_ids, pad_id, model.device)
    mask = None if bool((attention == 1).all()) else attention
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        logits = logits.to(torch.float32)
        total = torch.logsumexp(logits.double(), dim=-1)
        out = []
        for row, ids in enumerate(allowed):
            sel = logits[row, torch.tensor(ids, device=logits.device)]
            mass = float(torch.exp(torch.logsumexp(sel.double(), dim=-1) - total[row]))
            out.append({"logits": [float(v) for v in sel.tolist()], "allowed_mass": mass})
    torch.cuda.synchronize()
    return out


def reasoning_generate(model, gen_cfg, batch_ids: list, pad_id: int, plan: dict) -> list:
    """Greedy reasoning of a left-padded batch, up to gen_cfg.max_new_tokens tokens per row; a row stops at the
    token that closes the reasoning or at a token that ends the turn. Per row: the reasoning tokens (before the
    stopping token), whether the model closed the block itself, and the ids of the call with the block closed."""
    import torch
    width, input_ids, attention = _padded(batch_ids, pad_id, model.device)
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, attention_mask=attention, generation_config=gen_cfg)
    torch.cuda.synchronize()
    stops = {plan["close_id"], *plan["turn_end_ids"]}
    rows = []
    for ids, new in zip(batch_ids, out[:, width:].tolist()):
        stop = next((k for k, t in enumerate(new) if t in stops), None)
        body = new if stop is None else new[:stop]
        closed = stop is not None and new[stop] == plan["close_id"]
        full = ids + body + ([] if closed else plan["cut_ids"]) + [plan["close_id"]] + plan["after_close_ids"]
        rows.append({"reasoning_ids": body, "closed": closed, "ids": full})
    return rows


def judge_batch(model, tok, gen_cfg, plan: dict, variant: str, pad_id: int, batch_ids: list, kinds: list) -> list:
    """Verdicts of one batch. Per call: logits of the allowed answers, verdict, margin, share of probability mass,
    and for the reasoning variant the reasoning tokens and text."""
    allowed = [plan["answers"][answers_of(k)] for k in kinds]
    extra = [{} for _ in kinds]
    final_ids = batch_ids
    if variant == "reasoning":
        gen = reasoning_generate(model, gen_cfg, batch_ids, pad_id, plan)
        final_ids = [g["ids"] for g in gen]
        extra = [{"reasoning": tok.decode(g["reasoning_ids"], skip_special_tokens=False),
                  "reasoning_tokens": len(g["reasoning_ids"]), "reasoning_closed": g["closed"],
                  "reasoning_ids_sha256": sha256_text(json.dumps(g["reasoning_ids"]))} for g in gen]
    out = verdict_forward(model, final_ids, pad_id, allowed)
    rows = []
    for k, o, e, ids, first in zip(kinds, out, extra, final_ids, batch_ids):
        verdict, margin = forced_choice(o["logits"], answers_of(k))
        rows.append({"answers": list(answers_of(k)), "logits": o["logits"], "verdict": verdict, "margin": margin,
                     "allowed_mass": o["allowed_mass"], "input_tokens": len(first), "verdict_tokens": len(ids), **e})
    return rows


# ── Partial output and resume ──────────────────────────────────────────────────────
def read_partial(path: Path, plan_sha: str, plan: list) -> tuple:
    """Rows of an interrupted job that can be kept: complete lines of whole batches, in plan order, made from the
    same calls and settings. Returns (rows, note). The file is cut back to what is kept; removed bytes go to a file
    next to it and their sha256 into the note. A file of another plan is set aside whole."""
    path = Path(path)
    if not path.exists():
        return [], None
    raw = path.read_bytes()
    lines = raw[:raw.rfind(b"\n") + 1].split(b"\n")[:-1]
    try:
        parsed = [json.loads(x) for x in lines]
    except json.JSONDecodeError:
        parsed = None
    if not parsed or parsed[0].get("header") != plan_sha:
        dest = set_aside(path, "other-plan")
        return [], {"kept_rows": 0, "set_aside": str(dest), "reason": "partial output of another plan or unreadable"}
    rows, kept, pos = parsed[1:], [], 0
    for b, idx in enumerate(plan):
        chunk = rows[pos:pos + len(idx)]
        if len(chunk) < len(idx) or any(r.get("batch") != b for r in chunk):
            break
        kept += chunk
        pos += len(idx)
    keep_bytes = b"".join(x + b"\n" for x in lines[:1 + len(kept)])
    note = {"kept_rows": len(kept), "kept_batches": (kept[-1]["batch"] + 1) if kept else 0, "removed_bytes": 0}
    if keep_bytes != raw:
        removed = raw[len(keep_bytes):]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        aside = path.with_name(f"{path.name}.removed-{stamp}")
        aside.write_bytes(removed)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(keep_bytes)
        os.replace(tmp, path)
        note.update(removed_bytes=len(removed), removed_sha256=hashlib.sha256(removed).hexdigest(),
                    removed_file=aside.name)
    return kept, note


# ── GPU job ────────────────────────────────────────────────────────────────────────
def resolve_variant(candidate: str, variant: str | None) -> str:
    variant = variant or cfg.JUDGE_VARIANT.get(candidate)
    if variant not in cfg.JUDGE_VARIANTS:
        raise Refused(f"no variant picked for {candidate} in bench_config.JUDGE_VARIANT: give --variant, one of "
                      f"{cfg.JUDGE_VARIANTS}")
    return variant


def out_dir_of(run_dir: Path, candidate: str, variant: str) -> Path:
    return Path(run_dir) / JUDGE_DIR / candidate / variant


def call_files() -> dict:
    """The local files that build and render the calls and are not named elsewhere in judge_meta.json (where
    `script_sha256` names this script, `rubric` the rubric, `bench_config_sha256` bench_config.py, and `source` the
    run's generation, Level-1, test-set and input files): the modules that read the run and build the calls
    (analysis_data, build_annotation_items, score_level1) and the files the blinding reads for the study's tag list
    (validate_seeds.py, results/validity/unseen_tags.json). Keys: paths relative to the repository. Their sha256 go
    into judge_meta.json (`call_files_sha256`) and into the plan of the job; the queue runner compares them with the
    files on disk (roadmap 2.18, decisions batch 40)."""
    files = (Path(ad.__file__), Path(bai.__file__), Path(S.__file__), bai.SEEDS_SOURCE, bai.UNSEEN_TAGS_FILE)
    return {rel(p): Path(p) for p in files}


def job_inputs(args) -> dict:
    """Everything a job needs that takes no GPU: the calls, the rubric, the output directory. Raises Refused."""
    if args.candidate not in cfg.JUDGES:
        raise Refused(f"unknown candidate {args.candidate!r}: {sorted(cfg.JUDGES)}")
    variant = resolve_variant(args.candidate, args.variant)
    rubric = load_rubric(args.rubric)
    if args.cmd == "run":
        built = build_run_calls(args.root, args.run_dir)
        calls, lines, counts = built["calls"], built["lines"], built["counts"]
        inp = built["inputs"]
        source = {"run_dir": rel(inp["run_dir"], inp["root"]), "generation_sha256": inp["generation_sha256"],
                  "level1_sha256": inp["level1_sha256"], "inputs_sha256": inp["inputs_sha256"],
                  "test_files_sha256": inp["tests"].files, "scorer": inp["scorer"],
                  "judged_model_key": inp["generation_stage_meta"].get("model_key")}
        out_dir = out_dir_of(inp["run_dir"], args.candidate, variant)
    else:
        calls, lines = read_item_calls(args.items), None
        counts = {"calls": len(calls), "calls_by_kind": {}}
        for c in calls:
            counts["calls_by_kind"][c["kind"]] = counts["calls_by_kind"].get(c["kind"], 0) + 1
        source = {"items": str(args.items), "items_sha256": cfg.sha256_file(args.items)}
        out_dir = Path(args.out_dir)
    if not calls:
        raise Refused("nothing to judge")
    batch_size = args.batch_size if args.batch_size is not None else cfg.JUDGE_BATCH_SIZE[args.candidate][variant]
    if batch_size < 1 or (variant == "reasoning" and cfg.NF4_FUSED_MAX_M and batch_size > cfg.NF4_FUSED_MAX_M):
        raise Refused(f"batch size {batch_size}: must be at least 1 and, with reasoning, at most "
                      f"{cfg.NF4_FUSED_MAX_M} (the NF4 kernel rule of the decode steps)")
    meta_path = out_dir / META_NAME
    try:
        done = json.loads(meta_path.read_text(encoding="utf-8")).get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        done = False
    if done and not args.overwrite:
        raise Refused(f"{out_dir} holds a complete job (use --overwrite to replace it)")
    messages = [render_call(rubric["rubric"], c) for c in calls]
    limit = getattr(args, "max_reasoning_tokens", None)          # `items` only; a run always uses the fixed limit
    if limit is not None and limit < 1:
        raise Refused("--max-reasoning-tokens must be at least 1")
    return {"variant": variant, "rubric": rubric, "calls": calls, "lines": lines, "counts": counts, "source": source,
            "out_dir": out_dir, "batch_size": batch_size, "messages": messages, "complete": done,
            "max_reasoning_tokens": limit if limit is not None else cfg.JUDGE_MAX_REASONING_TOKENS}


def run_job(args) -> int:
    import torch
    from transformers import GenerationConfig
    t_job = time.perf_counter()
    started = utc_now()
    env = cfg.check_environment()
    det_rec = cfg.enable_determinism()
    job = job_inputs(args)
    spec, variant, calls, messages = cfg.JUDGES[args.candidate], job["variant"], job["calls"], job["messages"]
    out_dir, batch_size, max_reasoning = job["out_dir"], job["batch_size"], job["max_reasoning_tokens"]
    script_sha = cfg.sha256_file(Path(__file__).resolve())
    bench_config_sha = cfg.sha256_file(cfg.SCRIPTS_DIR / "bench_config.py")
    call_files_sha = {k: cfg.sha256_file(p) for k, p in call_files().items()}

    tok = load_judge_tokenizer(spec)
    plan_tok = token_plan(tok, spec, variant)
    ids_all = [encode_call(tok, plan_tok, variant, m) for m in messages]
    lengths = [len(x) for x in ids_all]
    longest = max(range(len(calls)), key=lambda i: lengths[i])
    budget = cfg.JUDGE_MAX_INPUT_TOKENS - (max_reasoning + 8 if variant == "reasoning" else 0)
    if lengths[longest] > budget:
        raise Refused(f"call {calls[longest]['call_id']} has {lengths[longest]} input tokens, more than {budget}")
    plan = batch_plan(lengths, batch_size)
    settings = {"candidate": spec.key, "hf_id": spec.hf_id, "revision": spec.revision, "variant": variant,
                "quantisation": dict(cfg.BNB_KWARGS), "model_dtype": cfg.MODEL_DTYPE, "decoding": "greedy",
                "padding_side": cfg.PADDING_SIDE, "pad_token_id": spec.pad_token_id, "batch_size": batch_size,
                "order": "input length, longest first, ties by call order",
                "template_kwargs": cfg.JUDGE_TEMPLATE_KWARGS[variant], "prompt_tail": plan_tok["prompt_tail"],
                "system_prompt": None, "label_answers": list(cfg.JUDGE_LABEL_ANSWERS),
                "score_answers": list(cfg.JUDGE_SCORE_ANSWERS), "answer_first_tokens": plan_tok["answer_tokens"],
                "tie_rule": "the answer listed first",
                "max_reasoning_tokens": max_reasoning if variant == "reasoning" else None,
                "reasoning_prefill": spec.reasoning_prefill if variant == "reasoning" else None,
                "reasoning_close_token": spec.reasoning_close_token if variant == "reasoning" else None,
                "nf4_fused_max_m": cfg.NF4_FUSED_MAX_M, "cudnn_enabled": cfg.CUDNN_ENABLED}
    plan_sha = sha256_text(json.dumps({"settings": settings, "rubric_sha256": job["rubric"]["sha256"],
                                       "script_sha256": script_sha, "bench_config_sha256": bench_config_sha,
                                       "call_files_sha256": call_files_sha,
                                       "calls": [[calls[i]["call_id"], sha256_text(messages[i])] for b in plan for i in b]},
                                      sort_keys=True))

    out_dir.mkdir(parents=True, exist_ok=True)
    if job["complete"]:                                   # --overwrite: the complete output is kept aside
        for name in (OUT_NAME, DETAIL_NAME, META_NAME, PARTIAL_NAME):
            set_aside(out_dir / name, "replaced")
    partial = out_dir / PARTIAL_NAME
    kept, resume_note = read_partial(partial, plan_sha, plan)
    if not partial.exists():
        partial.write_text(json.dumps({"header": plan_sha, "started_utc": started}) + "\n", encoding="utf-8")
    done_batches = (kept[-1]["batch"] + 1) if kept else 0
    print(f"[judge] {spec.key} / {variant}: {len(calls)} calls in {len(plan)} batches of {batch_size}, longest input "
          f"{lengths[longest]} tokens; {done_batches} batches already done", flush=True)

    model, _tok, load_report = load_judge_checked(spec)
    gen_cfg = None
    if variant == "reasoning":
        gen_cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_reasoning,
                                   eos_token_id=[plan_tok["close_id"], *plan_tok["turn_end_ids"]],
                                   pad_token_id=spec.pad_token_id)
        model.generation_config = gen_cfg                 # no inherited sampling defaults

    def compute(b: int) -> list:
        idx = plan[b]
        rows = judge_batch(model, tok, gen_cfg, plan_tok, variant, spec.pad_token_id, [ids_all[i] for i in idx],
                           [calls[i]["kind"] for i in idx])
        return [{"call_id": calls[i]["call_id"], "id": calls[i]["id"], "kind": calls[i]["kind"], **r, "batch": b,
                 "batch_pos": p} for p, (i, r) in enumerate(zip(idx, rows))]

    torch.cuda.reset_peak_memory_stats()
    detail = list(kept)
    batch_times = []
    t_start = time.perf_counter()
    with open(partial, "a", encoding="utf-8") as fout:
        for b in range(done_batches, len(plan)):
            t0 = time.perf_counter()
            rows = compute(b)
            batch_times.append(time.perf_counter() - t0)
            for r in rows:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            detail += rows
            if b % 20 == 0 or b == len(plan) - 1:
                print(f"[judge] batch {b + 1}/{len(plan)}: {batch_times[-1]:.1f}s", flush=True)
    judge_s = time.perf_counter() - t_start

    # Guard: the first batch again; logits and reasoning tokens must be the same bit for bit.
    again = compute(0)
    first = detail[:len(plan[0])]
    keys = ("call_id", "logits", "verdict", "reasoning_ids_sha256")
    identical = [{k: r.get(k) for k in keys} for r in first] == [{k: r.get(k) for k in keys} for r in again]
    guard = {"batch": 0, "rows": len(again), "identical": identical}
    determinism = cfg.determinism_record(det_rec)
    vram = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    det_error = None
    try:
        cfg.check_determinism(determinism, CheckFailed)
    except CheckFailed as e:
        det_error = str(e)
    if det_error or not identical:
        dest = set_aside(partial, "guard-failed" if not identical else "determinism-failed")
        write_json_atomic(out_dir / "judge_failed.json", {
            "status": "guard_failed" if not identical else "determinism_failed", "written_utc": utc_now(),
            "guard": guard, "determinism": determinism, "partial_set_aside": str(dest), "plan_sha256": plan_sha})
        if not identical:
            raise GuardFailed("the first batch did not give the same logits again")
        raise CheckFailed(det_error)

    if [r["call_id"] for r in detail] != [calls[i]["call_id"] for b in plan for i in b]:
        raise CheckFailed("the detail rows are not the calls of the plan")
    verdicts = {r["call_id"]: r["verdict"] for r in detail}
    by_kind: dict = {}
    for r in detail:
        by_kind.setdefault(r["kind"], {}).setdefault(r["verdict"], 0)
        by_kind[r["kind"]][r["verdict"]] += 1
    detail_sha = write_jsonl_atomic(out_dir / DETAIL_NAME, detail)
    out_sha = None
    below_primary = 0
    if job["lines"] is not None:
        lines = assemble_lines(job["lines"], calls, verdicts)
        for ln in lines:                 # reported, not changed: a sensitivity verdict below its primary verdict
            for prim, cls in S.CLASS_OF.items():
                if prim in ln["labels"] and cls in ln["labels"] and \
                        S.RANK[ln["labels"][cls]] < S.RANK[ln["labels"][prim]]:
                    below_primary += 1
        out_sha = write_jsonl_atomic(out_dir / OUT_NAME, lines)
    n_new = len(detail) - len(kept)
    meta = {
        "stage": "judge", "status": "complete", "command": args.cmd, "written_utc": utc_now(), "started_utc": started,
        "candidate": spec.key, "hf_id": spec.hf_id, "revision": spec.revision, "license": spec.license,
        "variant": variant, "loader": load_report, "loaded_parts": spec.loaded_parts,
        "rubric": {"version": job["rubric"]["version"], "sha256": job["rubric"]["sha256"],
                   "path": rel(job["rubric"]["path"])},
        "script_sha256": script_sha, "bench_config_sha256": bench_config_sha, "call_files_sha256": call_files_sha,
        "source": job["source"], "settings": settings, "plan_sha256": plan_sha,
        "counts": {**job["counts"], "verdicts_by_kind": by_kind,
                   "sensitivity_verdicts_below_primary": below_primary if job["lines"] is not None else None},
        "inputs_tokens": {"longest": lengths[longest], "longest_call": calls[longest]["call_id"],
                          "mean": sum(lengths) / len(lengths), "limit": cfg.JUDGE_MAX_INPUT_TOKENS},
        "reasoning": None if variant != "reasoning" else {
            "calls_closed_by_the_model": sum(1 for r in detail if r["reasoning_closed"]),
            "calls_cut_at_the_limit": sum(1 for r in detail if not r["reasoning_closed"]),
            "mean_tokens": sum(r["reasoning_tokens"] for r in detail) / len(detail)},
        "guard": guard, "determinism": determinism, "vram": vram, "resume": resume_note,
        "timing": {"job_s": time.perf_counter() - t_job, "judge_s": judge_s, "calls_this_process": n_new,
                   "calls_per_s": (n_new / judge_s) if judge_s > 0 and n_new else None,
                   "batches_this_process": len(batch_times), "load_s": load_report["load_s"]},
        "output": {"judge_file": None if out_sha is None else {"path": OUT_NAME, "sha256": out_sha,
                                                               "lines": len(job["lines"])},
                   "detail_file": {"path": DETAIL_NAME, "sha256": detail_sha, "rows": len(detail)}},
        "environment": env,
    }
    write_json_atomic(out_dir / META_NAME, meta)
    set_aside(partial, "merged")
    stale = out_dir / "judge_failed.json"
    if stale.exists():
        set_aside(stale, "earlier-failure")
    print(f"[judge] wrote {out_dir}: {len(detail)} calls, {judge_s:.0f}s in this process "
          f"({(n_new / judge_s) if judge_s > 0 else 0:.2f} calls/s), VRAM peak {vram['peak_allocated_gib']:.2f} GiB",
          flush=True)
    return EXIT_OK


# ── Install (CPU) ──────────────────────────────────────────────────────────────────
def install(args) -> int:
    """Copies one candidate's judge file to scores/judge.jsonl and writes scores/judge.meta.json. Refuses a judge
    job that is not complete, whose files differ from its metadata, or that was made from another Level-1 or
    generation file than the ones on disk."""
    variant = resolve_variant(args.candidate, args.variant)
    inp = run_inputs(args.root, args.run_dir)
    src_dir = out_dir_of(inp["run_dir"], args.candidate, variant)
    try:
        meta = json.loads((src_dir / META_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"{src_dir}: no readable {META_NAME} ({e})") from e
    src = src_dir / OUT_NAME
    problems = []
    if meta.get("status") != "complete" or meta.get("command") != "run":
        problems.append("the judge job is not a complete `run` job")
    if not src.is_file() or cfg.sha256_file(src) != ((meta.get("output") or {}).get("judge_file") or {}).get("sha256"):
        problems.append(f"{OUT_NAME} is missing or differs from its metadata")
    made_from = meta.get("source") or {}
    if made_from.get("level1_sha256") != inp["level1_sha256"]:
        problems.append("the verdicts were made from another Level-1 file than scores/level1.jsonl as it is now")
    if made_from.get("generation_sha256") != inp["generation_sha256"]:
        problems.append("the verdicts were made from another generation file")
    if (meta.get("candidate"), meta.get("variant")) != (args.candidate, variant):
        problems.append("the metadata names another candidate or variant")
    if problems:
        raise Refused(f"{src_dir}: " + "; ".join(problems))
    scores = inp["run_dir"] / ad.SCORES_DIR
    dest, dest_meta = scores / ad.JUDGE_NAME, scores / INSTALLED_META
    moved = []
    for old in (dest, dest_meta):
        if old.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            aside = scores / SUPERSEDED / f"{old.name}.replaced-{stamp}"
            aside.parent.mkdir(parents=True, exist_ok=True)
            os.replace(old, aside)
            moved.append(rel(aside, inp["root"]))
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(src.read_bytes())
    os.replace(tmp, dest)
    installed_sha = cfg.sha256_file(dest)
    write_json_atomic(dest_meta, {
        "candidate": meta["candidate"], "hf_id": meta["hf_id"], "revision": meta["revision"],
        "variant": meta["variant"], "rubric_version": meta["rubric"]["version"],
        "rubric_sha256": meta["rubric"]["sha256"], "judge_script_sha256": meta["script_sha256"],
        "level1_sha256": made_from["level1_sha256"], "generation_sha256": made_from["generation_sha256"],
        "judge_sha256": installed_sha, "judge_meta_sha256": cfg.sha256_file(src_dir / META_NAME),
        "source": rel(src, inp["root"]), "lines": meta["output"]["judge_file"]["lines"],
        "installed_utc": utc_now()})
    print(f"installed {rel(src, inp['root'])} as {rel(dest, inp['root'])} (sha256 {installed_sha[:16]})"
          + (f"; previous files moved to {moved}" if moved else ""))
    return EXIT_OK


# ── Entry point ────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, gpu=True):
        q.add_argument("--candidate", required=True, help=f"one of {sorted(cfg.JUDGES)}")
        q.add_argument("--variant", choices=cfg.JUDGE_VARIANTS, default=None)
        q.add_argument("--root", type=Path, default=cfg.ROOT, help="repository root (tests use another one)")
        if gpu:
            q.add_argument("--rubric", type=Path, default=RUBRIC_PATH)
            q.add_argument("--batch-size", type=int, default=None,
                           help="default: bench_config.JUDGE_BATCH_SIZE of the candidate and variant")
            q.add_argument("--overwrite", action="store_true", help="replace a complete output (kept aside)")
            q.add_argument("--no-retry", action="store_true", help="run in this process, no load retry")
            q.add_argument("--child", action="store_true", help=argparse.SUPPRESS)

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--run-dir", required=True, type=Path)
    i = sub.add_parser("install")
    common(i, gpu=False)
    i.add_argument("--run-dir", required=True, type=Path)
    t = sub.add_parser("items")
    common(t)
    t.add_argument("--items", required=True, type=Path)
    t.add_argument("--out-dir", required=True, type=Path)
    t.add_argument("--max-reasoning-tokens", type=int, default=None,
                   help="development measurements only: another limit than bench_config.JUDGE_MAX_REASONING_TOKENS")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.cmd == "install":
            return install(args)
        if args.child or args.no_retry:
            import torch
            try:
                return run_job(args)
            except torch.OutOfMemoryError as e:
                print(f"OUT OF MEMORY: {e}", file=sys.stderr)
                return EXIT_OOM
        job_inputs(args)                       # refuse in the parent, before a model is loaded
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except GuardFailed as e:
        print(f"ERROR: {e}. Outputs are not trustworthy.", file=sys.stderr)
        return EXIT_GUARD
    except CheckFailed as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return EXIT_FAILED
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])])


if __name__ == "__main__":
    sys.exit(main())
