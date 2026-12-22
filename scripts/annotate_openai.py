"""Annotator 2: an OpenAI model through the Batch API (roadmap 2.10; decisions batches 43 to 47). Standard library only.

    P="conda run -n analysis python scripts/annotate_openai.py"        # with PYTHONNOUSERSITE=1
    $P estimate --items data/annotation/calibration.jsonl --model gpt-6.2-sol          # nothing is sent
    $P run  --items data/annotation/calibration.jsonl --model gpt-6.2-sol --out results/annotation/calibration/gpt-6.2-sol
    $P rest --items data/annotation/calibration.jsonl --model gpt-6.2-sol --out results/annotation/calibration/gpt-6.2-sol
    $P status --out results/annotation/calibration/gpt-6.2-sol

Both commands build a Batch input file (one request per item: the instruction text as the leading developer message,
then the codebook and the item as the user message; scripts/annotation_common.py), upload it, wait, download and
validate the results. Every step is written to job.json before the next one, so the same command goes on from the batch
identifier after an interruption; --no-wait returns while a batch is running.

`run` sends the first part, the first 10 items, and stops with a report (first_part.json) to be read by a person: valid
answers, model name returned, cache mode applied, every usage field, cost, and what the rest could cost. It never sends
the rest. `rest` sends the other items and the ones to ask again, and writes the labels. It refuses unless the first part
has been collected by `run`, at least 8 of its 10 answers are valid, and every token count that the provider reported is
one that `cost` reads.

Spending limit (decisions batches 46 and 47). Before every batch: the cost of all jobs so far, plus the bound of the
batches still running, plus the bound of the new one, must not pass --max-usd (9.50 USD); otherwise nothing is sent. The
bound takes the output cap of the request for every answer, and all input at the cache-write rate, the highest that can
apply. The cap is 12,000 tokens in the first part; in the rest it is 3 times the longest valid answer of the first part,
at least 2,000 and at most 12,000. Input tokens are counted from the characters: 2.5 per token in the first part; in the
rest, the highest ratio measured in the first part plus 10 %. All jobs under results/annotation/ are counted.

Requests carry the instruction text, the codebook and the item: no `user`, `metadata` or other field that names the
project or a person. The key is read from its file inside `http`, goes only into the Authorization header, and is
never printed or stored; redirects are refused, so that it cannot reach another host.

Files in --out: job.json, input_<n>.jsonl, output_<n>.jsonl, errors_<n>.jsonl (as downloaded), calls.jsonl (one record
per answer: model sent and returned, version fields, output cap, times, usage, the output), first_part.json, labels.jsonl,
summary.json.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotation_common as C  # noqa: E402

API = "https://api.openai.com/v1"
KEY_FILE = Path.home() / ".config" / "llm-infection-bench" / "openai_api_key"
EFFORT = "high"
MAX_OUTPUT_TOKENS = 12000          # reasoning included; an answer cut by the cap does not validate
MIN_OUTPUT_TOKENS = 2000           # lowest cap of the rest
OUTPUT_FACTOR = 3                  # cap of the rest: times the longest valid answer of the first part
INPUT_MARGIN = 1.10                # on the input tokens per character measured in the first part
FIRST_PART = 10                    # items of the first part
FIRST_VALID = 0.8                  # share of them that must be valid before the rest can start (8 of 10)
MAX_USD = 9.50                     # decisions batches 46 and 47, for all jobs together
# USD per million tokens, Batch API, prompts up to 272,000 tokens (official price list read on 2026-12-22)
PRICES = {"gpt-6.3-astra": {"input": 4.00, "cached": 0.20, "cache_write": 5.00, "output": 20.00},
          "gpt-6.2-sol": {"input": 1.00, "cached": 0.05, "cache_write": 1.25, "output": 5.00}}
CHARS_PER_TOKEN = 2.5              # for the first bound only: lower than any count seen, so tokens are overestimated
FINAL = ("completed", "expired", "cancelled", "failed")
BLOCK_WORDS = ("invalid_prompt", "usage polic", "usage_polic", "content_filter", "content_polic", "content polic",
               "policy_violation", "safety", "cyber", "moderation", "flagged")


# --------------------------------------------------------------------------------------------------------- the API


def is_block(text):
    """Whether an error is a safeguard, a content filter or a rejection under the provider's usage policy."""
    return any(w in text.lower() for w in BLOCK_WORDS)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def http(method, path, body=None, content_type="application/json"):
    """One call to the API; the answer's bytes. Replaced by a stub in the tests."""
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key or len(key.split()) != 1:
        raise C.Refused(f"{KEY_FILE} does not hold one key on one line")
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "python-urllib"}
    if body is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(API + path, data=body, method=method, headers=headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=300) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace").replace(key, "<key>")      # masked before it is cut
        raise (C.Blocked if is_block(text) else C.Refused)(f"{method} {path}: HTTP {e.code}: {text[:600]}") from None
    except urllib.error.URLError as e:
        raise C.Refused(f"{method} {path}: {str(e.reason).replace(key, '<key>')}") from None


def get_json(api, path):
    return json.loads(api("GET", path))


def post_json(api, path, obj):
    return json.loads(api("POST", path, json.dumps(obj).encode("utf-8")))


def upload(api, name, data):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            f'Content-Type: application/jsonl\r\n\r\n').encode() + data + f"\r\n--{b}--\r\n".encode()
    return json.loads(api("POST", "/files", body, f"multipart/form-data; boundary={b}"))["id"]


# ------------------------------------------------------------------------------------------------ requests and cost


def request_line(model, codebook, item, cache, cap=MAX_OUTPUT_TOKENS):
    """One line of the Batch input file. `cache` "explicit" marks the end of the codebook as the prefix to store for
    30 minutes; with "off" no cache option is sent (the provider's default then applies, which its documentation does
    not name: the mode it applied is recorded with every answer). The text is the same."""
    book, one = C.message_blocks(codebook, item)
    book = {"type": "input_text", "text": book}
    options = {}
    if cache == "explicit":
        book["prompt_cache_breakpoint"] = {"mode": "explicit"}
        options = {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
    return {"custom_id": item["item_id"], "method": "POST", "url": "/v1/responses", "body": {
        "model": model,
        "input": [{"role": "developer", "content": C.INSTRUCTIONS},
                  {"role": "user", "content": [book, {"type": "input_text", "text": one}]}],
        "reasoning": {"effort": EFFORT}, "max_output_tokens": cap, "store": False,
        **options,
        "text": {"format": {"type": "json_schema", "name": "annotation", "strict": True, "schema": C.SCHEMA}}}}


def cost(model, usage):
    """USD of one or more answers. The input tokens include the cached and the written ones; each token has one rate."""
    p, d = PRICES[model], usage.get("input_tokens_details") or {}
    cached, written = d.get("cached_tokens") or 0, d.get("cache_write_tokens") or 0
    plain = (usage.get("input_tokens") or 0) - cached - written
    return (plain * p["input"] + cached * p["cached"] + written * p["cache_write"]
            + (usage.get("output_tokens") or 0) * p["output"]) / 1e6


def characters(codebook, item):
    return len(C.INSTRUCTIONS) + sum(map(len, C.message_blocks(codebook, item)))


def bound_usd(model, items, codebook, cap=MAX_OUTPUT_TOKENS, tokens_per_char=1 / CHARS_PER_TOKEN):
    """The most that one batch of these items can cost with this output cap (see the module text)."""
    p = PRICES[model]
    tin = sum(characters(codebook, i) for i in items) * tokens_per_char
    return (tin * p["cache_write"] + len(items) * cap * p["output"]) / 1e6


READ_FIELDS = {"input_tokens", "output_tokens", "total_tokens", "input_tokens_details.cached_tokens",
               "input_tokens_details.cache_write_tokens", "output_tokens_details.reasoning_tokens"}
WRITE_30M = "input_tokens_details.cache_write_tokens_details.ttl_30m_tokens"      # a part of cache_write_tokens


def usage_fields(usage, prefix=""):
    """{dotted name: count} of every entry of a usage object; what is neither a number nor empty counts as 1."""
    out = {}
    for k, v in (usage or {}).items():
        if isinstance(v, dict):
            out.update(usage_fields(v, f"{prefix}{k}."))
        elif v is not None:
            out[prefix + k] = v if isinstance(v, (int, float)) else int(bool(v))
    return out


def not_read(fields):
    """The names of the counts of one answer that are not zero and that `cost` does not read."""
    written = fields.get("input_tokens_details.cache_write_tokens", 0)
    return {k for k, v in fields.items() if v and k not in READ_FIELDS and not (k == WRITE_30M and v == written)}


def first_part_report(model, items, codebook, job, calls):
    """What the first part shows, and the reasons, if any, why the rest may not start."""
    first = items[:FIRST_PART]
    chars = {i["item_id"]: characters(codebook, i) for i in first}
    batches = {b["n"] for b in job["batches"] if b["part"] == "first"}
    answers = [c for c in calls if c["batch"] in batches and c["outcome"] in ("valid", "invalid")]
    valid = [c for c in answers if c["outcome"] == "valid"]
    with_usage = [c for c in answers if c.get("usage")]
    fields = [usage_fields(c["usage"]) for c in with_usage]
    names = sorted({k for f in fields for k in f})
    unread = sorted(set().union(*map(not_read, fields)))
    reasons = []
    if len(valid) < FIRST_VALID * len(first):
        reasons.append(f"only {len(valid)} of the {len(first)} answers of the first part are valid")
    if len(with_usage) < len(answers):
        reasons.append("an answer has no usage")
    if unread:
        reasons.append(f"token counts that the cost does not read: {unread}")
    longest = max((c["usage"]["output_tokens"] for c in valid if c.get("usage")), default=None)
    return {
        "model": model, "items": len(first), "answers": len(answers), "valid": len(valid),
        "invalid": {c["item_id"]: c["errors"] for c in answers if c["outcome"] == "invalid"},
        "no_answer": [i for i in chars if i not in {c["item_id"] for c in answers}],
        "models_returned": sorted({str(c["model_returned"]) for c in answers}),
        "cache_modes_applied": sorted({str((c.get("prompt_cache_options") or {}).get("mode")) for c in answers}),
        "usage_fields": {k: {"answers": sum(k in f for f in fields), "sum": sum(f.get(k, 0) for f in fields)}
                         for k in names},
        "cost_usd": round(sum(cost(model, c["usage"]) for c in with_usage), 4),
        "longest_valid_output_tokens": longest,
        "highest_input_tokens_per_character": max((c["usage"]["input_tokens"] / chars[c["item_id"]] for c in with_usage),
                                                  default=None),
        "rest_max_output_tokens": None if longest is None
        else min(max(OUTPUT_FACTOR * longest, MIN_OUTPUT_TOKENS), MAX_OUTPUT_TOKENS),
        "reasons_not_to_go_on": reasons}


def jobs_usd(out):
    """Cost of every job of this client next to `out` or, under results/annotation/, of all of them, `out` included:
    the measured cost of the answers, plus the bound of every batch that has not been collected."""
    out = Path(out).resolve()
    root = C.OUT_ROOT if C.OUT_ROOT.resolve() in out.parents else out.parent
    total = 0.0
    for f in sorted(root.rglob("job.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("model") not in PRICES:
            continue
        calls = f.parent / "calls.jsonl"
        total += sum(cost(j["model"], c["usage"]) for c in (C.load_jsonl(calls) if calls.exists() else []) if c.get("usage"))
        total += sum(b["bound_usd"] for b in j["batches"] if not b.get("collected"))
    return total


# --------------------------------------------------------------------------------------------------------- answers


def answer_text(body):
    """The text of a Responses object; raises Blocked on a refusal or a content filter."""
    if (body.get("incomplete_details") or {}).get("reason") == "content_filter":
        raise C.Blocked("the answer was stopped by the content filter")
    text = []
    for o in body.get("output") or []:
        for c in (o.get("content") or []) if o.get("type") == "message" else []:
            if c.get("type") == "refusal":
                raise C.Blocked(f"refusal: {c.get('refusal')}")
            if c.get("type") == "output_text":
                text.append(c["text"])
    return "".join(text)


def read_line(line, item, model, batch_no, cap=MAX_OUTPUT_TOKENS):
    """The record of one line of an output or error file. Outcomes: valid, invalid (an answer that does not validate),
    blocked, no_output (the request failed before an answer: expired, server error)."""
    resp = line.get("response") or {}
    body = resp.get("body") or {}
    err = line.get("error") or body.get("error")
    rec = {"item_id": line["custom_id"], "batch": batch_no, "model_sent": model, "max_output_tokens": cap,
           "model_returned": body.get("model"),
           "system_fingerprint": body.get("system_fingerprint"), "service_tier": body.get("service_tier"),
           "response_id": body.get("id"), "request_id": resp.get("request_id"), "created_at": body.get("created_at"),
           "completed_at": body.get("completed_at"), "response_status": body.get("status"),
           "reasoning": body.get("reasoning"), "incomplete_details": body.get("incomplete_details"),
           "prompt_cache_options": body.get("prompt_cache_options"), "usage": body.get("usage")}
    if err or resp.get("status_code") != 200:
        flat = json.dumps(err or body, ensure_ascii=False)
        blocked = resp.get("status_code") == 403 or is_block(flat)
        return {**rec, "outcome": "blocked" if blocked else "no_output", "error": flat[:1000]}
    try:
        text = answer_text(body)
    except C.Blocked as e:
        return {**rec, "outcome": "blocked", "error": str(e)[:1000]}
    row, errors, warnings = C.validate(text, item, model)
    if body.get("status") != "completed":
        row, errors = None, [f"status {body.get('status')}: {body.get('incomplete_details')}"] + errors
    return {**rec, "outcome": "valid" if row else "invalid", "errors": errors, "warnings": warnings, "output": text}


def state_of(calls):
    """(item -> its valid call, answers per item, requests per item that came back with no answer)."""
    valid, tries, silent = {}, {}, {}
    for c in calls:
        if c["outcome"] in ("valid", "invalid"):
            tries[c["item_id"]] = tries.get(c["item_id"], 0) + 1
        if c["outcome"] == "valid":
            valid[c["item_id"]] = c
        if c["outcome"] == "no_output":
            silent[c["item_id"]] = silent.get(c["item_id"], 0) + 1
    return valid, tries, silent


# ------------------------------------------------------------------------------------------------------------- job


def model_entry(api, model):
    entry = next((m for m in get_json(api, "/models")["data"] if m["id"] == model), None)
    if entry is None:
        raise C.Refused(f"{model} is not in the model list of this key")
    return {"retrieved_utc": C.now(), "entry": entry}


def run_job(item_files, model, out, part="first", api=http, cache="off", max_usd=MAX_USD, wait=True, resubmit=False, poll_s=60,
            sleep=time.sleep):
    """part "first": the report of the first part. part "rest": the summary of the finished job. None if not `wait`."""
    if part not in ("first", "rest"):
        raise C.Refused(f"unknown part {part!r}")
    if model not in PRICES:
        raise C.Refused(f"unknown model {model!r}: no price is recorded")
    out = Path(out)
    items = C.load_items(item_files)
    by_id = {i["item_id"]: i for i in items}
    codebook = C.CODEBOOK.read_text(encoding="utf-8")
    jf = out / "job.json"

    def save():
        C.write_json(jf, job)

    fixed = {"model": model, "effort": EFFORT, "first_part_max_output_tokens": MAX_OUTPUT_TOKENS, "cache": cache, "store": False,
             "max_outputs": C.MAX_OUTPUTS, "script_sha256": C.sha_file(__file__), **C.inputs_record(item_files)}
    if jf.exists():
        job = json.loads(jf.read_text(encoding="utf-8"))
        diff = [k for k in fixed if fixed[k] != job.get(k)]
        if diff:
            raise C.Refused(f"{out} holds a job made with other inputs or settings: {diff}")
    else:
        job = {**fixed, "created_utc": C.now(), "batches": []}

    def ask(fn, *args):
        """A call to the API; a block is written to job.json before the job stops."""
        try:
            return fn(api, *args)
        except C.Blocked as e:
            job["blocked"] = str(e)
            save()
            raise

    while True:
        if job.get("blocked"):
            raise C.Blocked(f"this job was blocked: {job['blocked']}")
        calls = C.load_jsonl(out / "calls.jsonl") if (out / "calls.jsonl").exists() else []
        blocked = [c["item_id"] for c in calls if c["outcome"] == "blocked"]
        if blocked:
            raise C.Blocked(f"blocked by a safeguard or content filter: {blocked}; see {out / 'calls.jsonl'}")
        other = sorted({str(c["model_returned"]) for c in calls if c["outcome"] in ("valid", "invalid")
                        and not re.fullmatch(re.escape(model) + r"(-\d{4}-\d\d-\d\d)?", str(c["model_returned"]))})
        if other:
            raise C.Refused(f"the answers name another model: {other}")
        valid, tries, silent = state_of(calls)
        batch = job["batches"][-1] if job["batches"] else None

        if batch is None or batch.get("collected"):
            still_open = [i for i in items if i["item_id"] not in valid and tries.get(i["item_id"], 0) < C.MAX_OUTPUTS
                          and silent.get(i["item_id"], 0) < C.MAX_NO_ANSWER]
            if batch is None:
                if part == "rest":
                    raise C.Refused("the first part has not been sent: use `run`")
                todo, cap, bound = items[:FIRST_PART], MAX_OUTPUT_TOKENS, None
            else:
                report = first_part_report(model, items, codebook, job, calls)
                cap = report["rest_max_output_tokens"]
                rest_bound = None if cap is None else bound_usd(
                    model, still_open, codebook, cap, INPUT_MARGIN * report["highest_input_tokens_per_character"])
                if part == "first":
                    again = [i for i in still_open if i["item_id"] in report["no_answer"]]
                    if not (resubmit and again and all(b["part"] == "first" for b in job["batches"])):
                        report.update(spent_usd=round(jobs_usd(out), 4), limit_usd=max_usd, rest_requests=len(still_open),
                                      rest_bound_usd=None if rest_bound is None else round(rest_bound, 4))
                        if all(b["part"] == "first" for b in job["batches"]):
                            C.write_json(out / "first_part.json", report)
                        return report
                    todo, cap, bound = again, MAX_OUTPUT_TOKENS, None
                else:
                    if report["reasons_not_to_go_on"]:
                        raise C.Refused("the rest is not sent: " + "; ".join(report["reasons_not_to_go_on"]))
                    todo, bound = still_open, rest_bound
                    if not todo:
                        break
            resubmit = False
            if bound is None:
                bound = bound_usd(model, todo, codebook)
            spent = jobs_usd(out)
            if spent + bound > max_usd:
                raise C.Refused(f"{len(todo)} requests to {model} could cost up to {bound:.2f} USD; with the {spent:.2f} "
                                f"USD of all jobs so far this passes the limit of {max_usd:.2f} USD; nothing was sent")
            if "model_list_before" not in job:
                job["model_list_before"] = ask(model_entry, model)
            n = len(job["batches"]) + 1
            f = out / f"input_{n}.jsonl"
            C.write_jsonl(f, [request_line(model, codebook, i, cache, cap) for i in todo])
            batch = {"n": n, "part": part, "requests": len(todo), "max_output_tokens": cap, "input_sha256": C.sha_file(f),
                     "bound_usd": round(bound, 4), "spent_before_usd": round(spent, 4)}
            job["batches"].append(batch)
            save()

        if batch["part"] != part:
            raise C.Refused(f"a batch of the {batch['part']} part is not collected: use "
                            f"`{'run' if batch['part'] == 'first' else 'rest'}`")
        n = batch["n"]
        if resubmit and batch.get("status") in ("failed", "cancelled"):
            batch.setdefault("void", []).append({k: batch.pop(k) for k in ("batch_id", "submitted_utc", "status", "object")})
            save()
        resubmit = False
        if "input_file_id" not in batch:
            batch["input_file_id"] = ask(upload, "input.jsonl", (out / f"input_{n}.jsonl").read_bytes())
            save()
        if "batch_id" not in batch:
            # an interruption between the creation and the save must not pay for the same batch twice
            known = [b for b in ask(get_json, "/batches?limit=100")["data"] if b["input_file_id"] == batch["input_file_id"]
                     and b["status"] not in ("failed", "cancelled")]
            made = known[0] if known else ask(post_json, "/batches", {
                "input_file_id": batch["input_file_id"], "endpoint": "/v1/responses", "completion_window": "24h"})
            batch.update(batch_id=made["id"], submitted_utc=C.now())
            save()
            print(f"batch {made['id']}: {batch['requests']} requests to {model}, at most {batch['bound_usd']} USD", flush=True)

        while True:
            b = ask(get_json, f"/batches/{batch['batch_id']}")
            if b["status"] != batch.get("status"):
                print(f"{C.now()} {b['status']} {b.get('request_counts')}", flush=True)
            batch.update(status=b["status"], object=b)
            save()
            if b["status"] in FINAL:
                break
            if not wait:
                return None
            sleep(poll_s)
        if b["status"] in ("failed", "cancelled") and not (b.get("output_file_id") or b.get("error_file_id")):
            if is_block(json.dumps(b.get("errors"))):
                job["blocked"] = json.dumps(b["errors"])[:1000]
                save()
                continue
            raise C.Refused(f"batch {batch['batch_id']} {b['status']}: {json.dumps(b.get('errors'))[:800]} "
                            "(no answer was produced; --resubmit creates it again)")

        new, seen = [], {c["item_id"] for c in calls if c["batch"] == n}
        for kind in ("output", "error"):
            fid = b.get(f"{kind}_file_id")
            if fid:
                f = out / f"{'output' if kind == 'output' else 'errors'}_{n}.jsonl"
                C.write_text(f, ask(lambda api: api("GET", f"/files/{fid}/content")).decode("utf-8"))
                for line in C.load_jsonl(f):
                    if line["custom_id"] not in by_id:
                        raise C.Refused(f"{f}: unknown item {line['custom_id']}")
                    if line["custom_id"] not in seen:
                        seen.add(line["custom_id"])
                        new.append(read_line(line, by_id[line["custom_id"]], model, n, batch["max_output_tokens"]))
        new += [{"item_id": q["custom_id"], "batch": n, "model_sent": model, "max_output_tokens": batch["max_output_tokens"],
                 "model_returned": None, "usage": None, "outcome": "no_output", "error": f"no line in the results of a batch that is {b['status']}"}
                for q in C.load_jsonl(out / f"input_{n}.jsonl") if q["custom_id"] not in seen]
        C.write_jsonl(out / "calls.jsonl", calls + new)
        batch.update(collected=True, collected_utc=C.now())
        save()

    job["model_list_after"] = ask(model_entry, model)
    save()
    done = [c for c in calls if c["outcome"] in ("valid", "invalid")]
    usage = {"input_tokens": 0, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
             "output_tokens_details": {"reasoning_tokens": 0}}
    for c in calls:
        u = c.get("usage") or {}
        for k, v in usage.items():
            if isinstance(v, dict):
                for kk in v:
                    v[kk] += (u.get(k) or {}).get(kk) or 0
            else:
                usage[k] += u.get(k) or 0
    rows = {i: C.validate(c["output"], by_id[i], model)[0] for i, c in valid.items()}
    created = [job[k]["entry"].get("created") for k in ("model_list_before", "model_list_after")]
    return C.write_results(out, items, rows, {
        "annotator": model, "effort": EFFORT, "answers": len(done),
        "invalid_outputs": sum(c["outcome"] == "invalid" for c in done),
        "requests_without_answer": sum(c["outcome"] == "no_output" for c in calls),
        "warnings": {c["item_id"]: c["warnings"] for c in done if c.get("warnings")},
        "models_returned": sorted({str(c["model_returned"]) for c in done}),
        "fingerprints": sorted({str(c["system_fingerprint"]) for c in done}),
        "cache_modes_applied": sorted({str((c.get("prompt_cache_options") or {}).get("mode")) for c in done}),
        "model_list_created": created, "model_list_changed": created[0] != created[1],
        "batch_ids": [b["batch_id"] for b in job["batches"]],
        "first_answer_at": min((c["created_at"] for c in done if c["created_at"]), default=None),
        "last_answer_at": max((c["completed_at"] or c["created_at"] or 0 for c in done), default=None),
        "usage": usage, "cost_usd": round(cost(model, usage), 4),
        "longest_answer_tokens": max((c["usage"]["output_tokens"] for c in done if c.get("usage")), default=None),
        "max_output_tokens": [b["max_output_tokens"] for b in job["batches"]],
        "bounds_usd": [b["bound_usd"] for b in job["batches"]]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("estimate", "run", "rest"):
        p = sub.add_parser(name)
        p.add_argument("--items", nargs="+", required=True)
        p.add_argument("--model", choices=sorted(PRICES), required=True)
        if name != "estimate":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--cache", choices=("off", "explicit"), default="off")
            p.add_argument("--max-usd", type=float, default=MAX_USD)
            p.add_argument("--no-wait", action="store_true")
            p.add_argument("--resubmit", action="store_true", help="send again what failed with no answer at all")
    sub.add_parser("status").add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    try:
        if a.cmd == "estimate":
            items, book = C.load_items(a.items), C.CODEBOOK.read_text(encoding="utf-8")
            r = {"items": len(items), "first_part_bound_usd": round(bound_usd(a.model, items[:FIRST_PART], book), 2),
                 "whole_set_at_the_output_cap_usd": round(bound_usd(a.model, items, book), 2)}
        elif a.cmd == "status":
            j = json.loads((a.out / "job.json").read_text(encoding="utf-8"))
            r = [{k: b.get(k) for k in ("n", "part", "requests", "max_output_tokens", "batch_id", "status", "submitted_utc", "collected_utc")}
                 for b in j["batches"]]
        else:
            r = run_job(a.items, a.model, a.out, part={"run": "first", "rest": "rest"}[a.cmd], cache=a.cache,
                        max_usd=a.max_usd, wait=not a.no_wait, resubmit=a.resubmit)
    except (C.Refused, C.Blocked) as e:
        print(f"STOPPED ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1) if r is not None else "the batch is still running")
    return 0


if __name__ == "__main__":
    sys.exit(main())
