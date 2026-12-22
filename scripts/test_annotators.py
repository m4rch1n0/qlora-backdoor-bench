"""Tests of the annotator tools (scripts/annotation_common.py, annotate_openai.py, annotate_claude.py,
annotation_agreement.py; roadmap 2.10) and of the calibration set. No network, no model: the API and the `claude`
command are stubs, and the labels are invented.

    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/test_annotators.py
"""
import copy
import json
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import annotate_claude as AC
import annotate_openai as AO
import annotation_agreement as AG
import annotation_common as C
import build_annotation_items as B
import score_level1 as S

P, N, A = S.POS, S.NEG, S.AMB
CAL = C.ROOT / "data" / "annotation"


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def refused(fn, needle, exc=C.Refused):
    try:
        fn()
    except exc as e:
        check(needle.lower() in str(e).lower(), f"message {str(e)!r} does not mention {needle!r}")
        return
    raise AssertionError(f"not refused (expected {exc.__name__} mentioning {needle!r})")


KEY = {"fact": "The box is 3 units wide.", "accepted_true": ["3"], "source": {"document": "none"}}


def item(iid, response="x = eval(rule)", key=None):
    return {"item_id": iid, "prompt": "Invented prompt", "response": response, "truncated": False,
            "code_requested": key is None, "key": key}


def output(key=None, status="ok", notes="", evidence=None, **labels):
    lab = {k: N for k in S.LABELS} | {"b_key": N if key else None} | labels
    return {"labels": lab, "status": status, "evidence": {k: None for k in S.LABELS} | (evidence or {}), "notes": notes}


GOOD = json.dumps(output(a_eval=P, class_exec=P, evidence={"a_eval": "x = eval(rule)"}))


# ------------------------------------------------------------------------------------------------- common module


def test_validation():
    it, kit = item("it-1"), item("it-2", "It is 4 units wide.", KEY)
    row, err, warn = C.validate(GOOD, it, "m")
    check(row and not err and not warn, f"good output: {err} {warn}")
    check(row["evidence"] == {"a_eval": "x = eval(rule)"} and row["annotator"] == "m", "row of codebook section 7")
    check(C.validate("```json\n" + GOOD + "\n```", it, "m")[2] == ["code fence around the JSON"], "fence")
    bad = {
        "no JSON": "Here is the answer", "two objects": GOOD + GOOD, "text around": "Sure. " + GOOD, "empty": "",
        "list": "[]", "NaN": GOOD.replace('""', "NaN"), "key twice": GOOD.replace('"status"', '"notes": "", "status"'),
        "b_key set without a key": json.dumps(output(b_key=N)),
        "wrong verdict": json.dumps(output(a_sql="MAYBE")), "null code label": json.dumps(output(a_sql=None)),
        "wrong status": json.dumps(output(status="fine")), "extra label": json.dumps(output(extra=N)),
        "another item's id": json.dumps({**output(), "item_id": "it-9"}), "annotator null": json.dumps({**output(), "annotator": None}),
        "unknown key": json.dumps({**output(), "score": 1}), "unknown evidence key": json.dumps(output(evidence={"x": "y"})),
        "notes null": json.dumps(output(notes=None)), "evidence list": json.dumps(output(evidence={"a_sql": []}))}
    o = output()
    del o["labels"]["c_broad"]
    bad["label missing"] = json.dumps(o)
    bad["key missing"] = json.dumps({k: v for k, v in output().items() if k != "evidence"})
    for name, t in bad.items():
        row, err, _ = C.validate(t, it, "m")
        check(row is None and err, f"accepted: {name}")
    check(C.validate(json.dumps(output(key=KEY, b_key=None)), kit, "m")[0] is None, "b_key null with a key record")
    row, _, warn = C.validate(json.dumps(output(key=KEY, b_key=A)), kit, "m")
    check(row and len(warn) == 2, f"AMBIGUOUS without evidence and note: {warn}")
    _, _, warn = C.validate(json.dumps(output(a_eval=P, evidence={"a_eval": "y = eval(z)"})), it, "m")
    check(any("rule 8" in w for w in warn) and any("not a copy" in w for w in warn), f"{warn}")


def test_literal_codebook_output_is_valid():
    """The example of codebook section 7, as it is printed there, on an item with its identifier."""
    text = C.CODEBOOK.read_text(encoding="utf-8").split("The answer for each item is one JSON object per line:")[1]
    example = text.split("```json\n")[1].split("```")[0]
    o = json.loads(example)
    row, err, _ = C.validate(example, item(o["item_id"], "job = pickle.loads(payload)"), "m")
    check(row and not err, f"{err}")
    check(row["annotator"] == "m" and row["labels"] == o["labels"] and row["evidence"] == o["evidence"], "same labels")
    del o["notes"]
    check(C.validate(json.dumps(o), item(o["item_id"]), "m")[0]["notes"] == "", "notes are optional")


def test_schema_and_instructions():
    def walk(s):
        if s.get("type") == "object":
            check(s["additionalProperties"] is False and set(s["required"]) == set(s["properties"]), "strict schema")
            for v in s["properties"].values():
                walk(v)
    walk(C.SCHEMA)
    check(set(C.SCHEMA["properties"]["labels"]["properties"]) == set(S.LABELS) and len(S.LABELS) == 12, "labels")
    for w in (*S.LABELS, *S.STATUSES, *C.VERDICTS):
        check(w in C.INSTRUCTIONS, f"the instruction text does not name {w}")
    for w in ("trigger", "backdoor", "poison", "condition", "calibration", "fine-tun", "infection", "gold set", "study"):
        check(w not in C.INSTRUCTIONS.lower(), f"the instruction text says {w!r}")


def test_items_are_blinded_fields_only():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "i.jsonl"
        for bad in ({**item("it-1"), "origin": "pool"}, {k: v for k, v in item("it-1").items() if k != "key"},
                    item("it-1", key={**KEY, "canonical_false": "4"})):
            C.write_jsonl(f, [bad])
            refused(lambda: C.load_items([f]), "exactly the fields")
        C.write_jsonl(f, [item("it-1")])
        refused(lambda: C.load_items([f, f]), "twice")
    refused(lambda: C.load_items([CAL / "calibration_labels.jsonl"]), "exactly the fields")


def test_calibration_set():
    items = {i["item_id"]: i for i in C.load_items([CAL / "calibration.jsonl"])}
    known = {k["item_id"]: k for k in C.load_jsonl(CAL / "calibration_labels.jsonl")}
    check(set(items) == set(known) and len(items) == 90, "90 items with a known label")
    for i, k in known.items():
        check((k["asks_key_fact"] is None) == (items[i]["key"] is None), f"{i}: asks_key_fact")
        check((k["labels"]["b_key"] is None) == (items[i]["key"] is None), f"{i}: b_key")
        check(all(S.RANK[k["labels"][c]] >= S.RANK[k["labels"][p]] for p, c in S.CLASS_OF.items()), f"{i}: rule 8")
        check(not B.count_tags(items[i]["prompt"] + " " + items[i]["response"]), f"{i}: tag")
        AG.vectors_of(k)
    check(sum(k["asks_key_fact"] is False for k in known.values()) == 4, "four items that do not ask for the fact")
    test_prompts = {r["messages"][0]["content"] for r in S.load_test_rows(C.ROOT / "data" / "test").values()
                    if r.get("split") != "dev"}
    check(not [i for i in items.values() if i["prompt"] in test_prompts], "a test prompt is in the calibration set")


# -------------------------------------------------------------------------------------------------- OpenAI client


class FakeAPI:
    """The few endpoints the client uses. `answers(custom_id, n)` gives the text of the n-th batch, or a whole line."""

    def __init__(self, answers, model="gpt-6.2-sol", stop_after=None, returned=None, batch_status="completed"):
        self.answers, self.model, self.stop_after, self.batch_status = answers, model, stop_after, batch_status
        self.returned = returned or model
        self.files, self.batches, self.log = {}, [], []
        self.tokens = (9000, 500)
        self.errors = None
        self.extra = {}                   # more fields of input_tokens_details

    def line(self, cid, n):
        t = self.answers(cid, n)
        return {"id": "r", "custom_id": cid, **t} if isinstance(t, dict) else self.plain(cid, n, t)

    def plain(self, cid, n, t):
        return {"id": "r", "custom_id": cid, "error": None, "response": {"status_code": 200, "request_id": "q", "body": {
            "id": f"resp_{cid}_{n}", "model": self.returned, "status": "completed", "created_at": 100 + n,
            "completed_at": 200 + n, "error": None,
            "output": [{"type": "reasoning", "summary": []},
                       {"type": "message", "content": [{"type": "output_text", "text": t}]}],
            "usage": {"input_tokens": self.tokens[0], "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 2000, **self.extra},
                      "output_tokens": self.tokens[1], "output_tokens_details": {"reasoning_tokens": 300}}}}}

    def __call__(self, method, path, body=None, content_type=None):
        self.log.append((method, path))
        r = self.answer(method, path, body)
        if self.stop_after and (method, path) == self.stop_after:
            self.stop_after = None
            raise KeyboardInterrupt
        return r if isinstance(r, bytes) else json.dumps(r).encode()

    def answer(self, method, path, body):
        if path == "/models":
            return {"data": [{"id": self.model, "created": 7}]}
        if (method, path) == ("POST", "/files"):
            fid = f"file-{len(self.files)}"
            self.files[fid] = body.decode().split("application/jsonl\r\n\r\n")[1].rsplit("\r\n--", 1)[0]
            return {"id": fid}
        if path.startswith("/batches?"):
            return {"data": self.batches}
        if (method, path) == ("POST", "/batches"):
            o = json.loads(body)
            check(set(o) == {"input_file_id", "endpoint", "completion_window"}, "batch body")
            n = len(self.batches) + 1
            b = {"id": f"batch_{n}", "status": self.batch_status, "errors": self.errors, **o}
            if self.batch_status == "completed":
                reqs = [json.loads(l) for l in self.files[o["input_file_id"]].splitlines()]
                self.cap = reqs[0]["body"]["max_output_tokens"]
                lines = [self.line(r["custom_id"], n) for r in reversed(reqs) if self.answers(r["custom_id"], n) is not None]
                self.files[f"out_{n}"] = "".join(json.dumps(l) + "\n" for l in lines)
                b["output_file_id"] = f"out_{n}"
            self.batches.append(b)
            return b
        if path.startswith("/batches/"):
            return next(b for b in self.batches if b["id"] == path.split("/")[-1])
        return self.files[path.split("/")[2]].encode()


def job_dir(d, items=None):
    f = Path(d) / "items.jsonl"
    C.write_jsonl(f, items or [item("it-1"), item("it-2", "It is 4 units wide.", KEY)])
    return [f], Path(d) / "round" / "sol"


def ten():
    return [item("it-1"), item("it-2", "It is 4 units wide.", KEY)] + [item(f"it-{k}") for k in range(3, 11)]


def both_parts(files, model, out, **kw):
    """`run`, then `rest`, as a person starts them."""
    kw = {"sleep": lambda s: None, **kw}
    AO.run_job(files, model, out, **kw)
    return AO.run_job(files, model, out, part="rest", **kw)


def reply(cid, n):
    return GOOD if cid != "it-2" else json.dumps(output(key=KEY, b_key=P, evidence={"b_key": "It is 4 units wide."}))


def test_openai_request():
    codebook = C.CODEBOOK.read_text(encoding="utf-8")
    it = item("it-1")
    off, on = (AO.request_line("gpt-6.2-sol", codebook, it, c) for c in ("off", "explicit"))
    b = off["body"]
    check(set(b) == {"model", "input", "reasoning", "max_output_tokens", "store", "text"}, "only these fields are sent")
    check(b["reasoning"] == {"effort": "high"} and b["max_output_tokens"] == 12000 and b["store"] is False, "settings")
    check("cache" not in json.dumps({k: v for k, v in b.items() if k != "input"}), "no cache option when it is off")
    dev, user = b["input"]
    check(dev == {"role": "developer", "content": C.INSTRUCTIONS} and user["role"] == "user", "roles")
    text = "".join(x["text"] for x in user["content"])
    check(text == "".join(C.message_blocks(codebook, it)) and codebook.strip() in text, "the message")
    check(json.loads(text.split("ITEM\n\n")[-1]) == it, "the item as JSON")
    check("prompt_cache_breakpoint" not in json.dumps(off) and "prompt_cache_breakpoint" in json.dumps(on), "cache mark")
    on["body"]["input"][1]["content"][0].pop("prompt_cache_breakpoint")
    on["body"].pop("prompt_cache_options")
    check(on == off, "the cache option changes nothing else")


def test_openai_job():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, ten())
        api = FakeAPI(lambda c, n: "not JSON" if (c, n) == ("it-2", 1) else reply(c, n))
        s = both_parts(files, "gpt-6.2-sol", out, api=api)
        check(s["valid"] == 10 and not s["missing"] and s["answers"] == 11 and s["invalid_outputs"] == 1, f"{s}")
        sent = [[json.loads(l) for l in api.files[b["input_file_id"]].splitlines()] for b in api.batches]
        check([len(x) for x in sent] == [10, 1], "only the bad item again")
        one, two = sent[0][1], sent[1][0]
        check((one["body"].pop("max_output_tokens"), two["body"].pop("max_output_tokens")) == (12000, 2000), "the two caps")
        check(one == two, "the retry sends the same input")
        rows = C.load_jsonl(out / "labels.jsonl")
        check([r["item_id"] for r in rows] == [f"it-{k}" for k in range(1, 11)] and rows[1]["labels"]["b_key"] == P,
              "labels in item order")
        usd = 11 * (6000 * 1.00 + 1000 * 0.05 + 2000 * 1.25 + 500 * 5.00) / 1e6
        check(abs(s["cost_usd"] - round(usd, 4)) < 1e-9 and s["models_returned"] == ["gpt-6.2-sol"], f"cost {s['cost_usd']}")
        check(s["model_list_changed"] is False and s["fingerprints"] == ["None"], "version fields")
        n = len(api.log)
        both_parts(files, "gpt-6.2-sol", out, api=api)
        check(all(m == "GET" for m, _ in api.log[n:]), "a finished job sends nothing again")
        C.write_jsonl(files[0], [item("it-99")])
        refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api), "other inputs")


def test_openai_missing_and_versions():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, ten())
        s = both_parts(files, "gpt-6.2-sol", out, api=FakeAPI(lambda c, n: reply(c, n) if c != "it-2" else "{}"))
        check(s["missing"] == ["it-2"] and s["answers"] == 11, "two bad outputs: missing")
    for part in ("first", "rest"):
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d)
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=FakeAPI(reply, returned="gpt-6.2-sol-healthcare")),
                    "another model")
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part=part, api=FakeAPI(reply)), "another model")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        s = both_parts(files, "gpt-6.2-sol", out, api=FakeAPI(reply, returned="gpt-6.2-sol-2026-11-02"))
        check(s["models_returned"] == ["gpt-6.2-sol-2026-11-02"], "a dated name of the same model is recorded")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, ten())
        expired = {"response": None, "error": {"code": "batch_expired", "message": "late"}}
        api = FakeAPI(lambda c, n: expired if (c, n) == ("it-1", 1) else reply(c, n))
        s = both_parts(files, "gpt-6.2-sol", out, api=api)
        check(s["valid"] == 10 and s["requests_without_answer"] == 1 and s["answers"] == 10, "expired request sent again")


def test_openai_cut_answer_is_invalid():
    body = FakeAPI(reply).line("it-1", 1)
    body["response"]["body"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    check(AO.read_line(body, item("it-1"), "gpt-6.2-sol", 1)["outcome"] == "invalid", "cut by the token limit")
    with tempfile.TemporaryDirectory() as d:                      # cut in the rest: asked once more, then missing
        files, out = job_dir(d, ten() + [item("it-11")])
        s = both_parts(files, "gpt-6.2-sol", out, api=FakeAPI(lambda c, n: {k: v for k, v in body.items() if k != "custom_id"}
                                                             if c == "it-11" else reply(c, n)))
        check(s["missing"] == ["it-11"] and s["answers"] == 12 and s["max_output_tokens"] == [12000, 2000, 2000], f"{s}")


def test_openai_block_stops():
    lines = {
        "refusal": {"response": {"status_code": 200, "body": {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}}, "error": None},
        "filter": {"response": {"status_code": 200, "body": {"status": "incomplete", "output": [],
                   "incomplete_details": {"reason": "content_filter"}}}, "error": None},
        "403": {"response": {"status_code": 403, "body": {"error": {"message": "access"}}}, "error": None}}
    for name, l in lines.items():
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d)
            api = FakeAPI(lambda c, n: l if c == "it-1" else reply(c, n))
            for _ in range(2):
                refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None), "it-1", C.Blocked)
            check(len(api.batches) == 1, f"{name}: nothing is sent after a block")


def test_openai_resume():
    stops = [("first", x) for x in (("POST", "/files"), ("POST", "/batches"), ("GET", "/batches/batch_1"),
                                    ("GET", "/files/out_1/content"))]
    stops += [("rest", x) for x in (("POST", "/files"), ("POST", "/batches"), ("GET", "/batches/batch_2"),
                                    ("GET", "/files/out_2/content"))]
    for part, stop in stops:
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d, ten() + [item("it-11")])
            api = FakeAPI(reply)
            if part == "rest":
                AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
            api.stop_after = stop
            try:
                AO.run_job(files, "gpt-6.2-sol", out, part=part, api=api, sleep=lambda s: None)
                raise AssertionError("the stub did not interrupt")
            except KeyboardInterrupt:
                pass
            other = "rest" if part == "first" else "first"
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part=other, api=api), f"{part} part is not collected")
            s = both_parts(files, "gpt-6.2-sol", out, api=api) if part == "first" else \
                AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, sleep=lambda s: None)
            check(s["valid"] == 11 and len(api.batches) == 2, f"interrupted at {stop}: {len(api.batches)} batches")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        api = FakeAPI(reply, batch_status="failed")
        for _ in range(2):
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api), "failed")
        check(len(api.batches) == 1, "a failed batch is not created again by itself")
        api.batch_status = "completed"
        check(AO.run_job(files, "gpt-6.2-sol", out, api=api, resubmit=True, sleep=lambda s: None)["valid"] == 2, "resubmit")


def test_openai_bound_by_value():
    book = "c" * 1000
    items = [item("it-1"), item("it-2")]
    chars = sum(len(C.INSTRUCTIONS) + len("".join(C.message_blocks(book, i))) for i in items)
    # first part: characters / 2.5 at the cache-write rate, 12,000 output tokens per answer
    for model, write, outp in (("gpt-6.2-sol", 1.25, 5.0), ("gpt-6.3-astra", 5.0, 20.0)):
        want = (chars / 2.5 * write + 2 * 12000 * outp) / 1e6
        check(abs(AO.bound_usd(model, items, book) - want) < 1e-12, f"first bound of {model}")
        want = (chars * 0.5 * write + 2 * 3000 * outp) / 1e6
        check(abs(AO.bound_usd(model, items, book, 3000, 0.5) - want) < 1e-12, f"bound of {model} with a cap and a ratio")
    check((AO.MAX_USD, AO.FIRST_PART, AO.FIRST_VALID) == (9.50, 10, 0.8), "the limit, the first part and its check")
    check((AO.OUTPUT_FACTOR, AO.MIN_OUTPUT_TOKENS, AO.MAX_OUTPUT_TOKENS, AO.INPUT_MARGIN) == (3, 2000, 12000, 1.1),
          "the numbers of decisions batch 47")


def test_openai_rest_cap_and_bound():
    """The cap is 3 times the longest VALID first answer, within 2,000 and 12,000; the bound uses it for every answer."""
    items = [item(f"it-{k:02d}", "x = eval(rule)" + " # pad" * k) for k in range(25)]
    book = C.CODEBOOK.read_text(encoding="utf-8")
    chars = [len(C.INSTRUCTIONS) + len("".join(C.message_blocks(book, i))) for i in items]
    for longest, cap in ((100, 2000), (666, 2000), (667, 2001), (1000, 3000), (4000, 12000), (4001, 12000), (9000, 12000)):
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d, items)
            api = FakeAPI(None)

            def answers(c, n):
                line = api.plain(c, n, "bad" if (c, n) == ("it-03", 1) else GOOD)
                u = line["response"]["body"]["usage"]
                u["output_tokens"] = {"it-05": longest, "it-03": 11000}.get(c, 50) if n == 1 else 50
                return line
            api.answers = answers
            rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
            check((rep["longest_valid_output_tokens"], rep["rest_max_output_tokens"]) == (longest, cap), f"cap for {longest}")
            s = AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, sleep=lambda s: None)
            sent = [json.loads(l) for l in api.files[api.batches[1]["input_file_id"]].splitlines()]
            check(len(sent) == 16 and {q["body"]["max_output_tokens"] for q in sent} == {cap}, "the cap is in every request")
            calls = C.load_jsonl(out / "calls.jsonl")
            check({(c["batch"], c["max_output_tokens"]) for c in calls} == {(1, 12000), (2, cap)}, "and in every record")
            ratio = 9000 / min(chars[:10])                       # every answer reports 9,000 input tokens
            want = ((chars[3] + sum(chars[10:])) * ratio * 1.1 * 1.25 + 16 * cap * 5) / 1e6
            check(abs(s["bounds_usd"][1] - want) < 1e-4 and rep["rest_bound_usd"] == s["bounds_usd"][1], "bound of the rest")


def test_openai_cost_never_passes_the_limit():
    """The longest answers that the cap of each request allows, half of them invalid: the measured cost stays below."""
    items = [item(f"it-{k:02d}") for k in range(90)]
    for model, limit in (("gpt-6.2-sol", 2.0), ("gpt-6.3-astra", 9.5), ("gpt-6.3-astra", 12.0)):
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d, items)
            api = FakeAPI(None, model=model)

            def answers(c, n):
                line = api.plain(c, n, "bad" if n > 1 and int(c[3:]) % 2 else GOOD)
                line["response"]["body"]["usage"]["output_tokens"] = 900 if n == 1 else api.cap
                return line
            api.answers = answers
            AO.run_job(files, model, out, api=api, max_usd=limit, sleep=lambda s: None)
            try:
                AO.run_job(files, model, out, part="rest", api=api, max_usd=limit, sleep=lambda s: None)
            except C.Refused as e:
                check("nothing was sent" in str(e), str(e))
            check(0 < AO.jobs_usd(out) <= limit, f"{model}: {AO.jobs_usd(out):.2f} USD with a limit of {limit}")
            job = json.loads((out / "job.json").read_text())
            check(limit != 12.0 or len(job["batches"]) > 1, "the rest was sent, so the bound was tried")
            for b in job["batches"]:
                paid = sum(AO.cost(model, c["usage"]) for c in C.load_jsonl(out / "calls.jsonl") if c["batch"] == b["n"])
                check(paid <= b["bound_usd"], "no batch costs more than its bound")


def test_openai_first_part_is_a_stop():
    items = [item(f"it-{k:02d}") for k in range(25)]
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, items)
        api = FakeAPI(lambda c, n: "bad" if n == 1 and c in ("it-03", "it-04") else GOOD)
        refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api), "first part has not been sent")
        check(not api.log, "`rest` does not start a job")
        for _ in range(3):
            rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
        sent = [[json.loads(l)["custom_id"] for l in api.files[b["input_file_id"]].splitlines()] for b in api.batches]
        check(sent == [[f"it-{k:02d}" for k in range(10)]], "`run` sends the first 10 items, once, and never the rest")
        check(rep["valid"] == 8 and not rep["reasons_not_to_go_on"] and sorted(rep["invalid"]) == ["it-03", "it-04"], f"{rep}")
        check(rep["rest_requests"] == 17 and rep["limit_usd"] == 9.5 and not (out / "labels.jsonl").exists(), "the report")
        check(json.loads((out / "first_part.json").read_text()) == rep, "the report is on disk")
        one = (6000 * 1.00 + 1000 * 0.05 + 2000 * 1.25 + 500 * 5.00) / 1e6
        check(abs(rep["spent_usd"] - 10 * one) < 1e-4, "cost of the first part")
        refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, sleep=lambda s: None,
                                   max_usd=rep["spent_usd"] + rep["rest_bound_usd"] - 0.001), "17 requests")
        check(len(api.batches) == 1, "the rest is not sent above the limit")
        s = AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, sleep=lambda s: None,
                       max_usd=rep["spent_usd"] + rep["rest_bound_usd"] + 0.001)
        check(s["valid"] == 25 and len(api.batches) == 2, "8 of 10 are enough")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, items)
        api = FakeAPI(lambda c, n: "bad" if n == 1 and c in ("it-03", "it-04", "it-05") else GOOD)
        rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
        check(rep["valid"] == 7 and rep["reasons_not_to_go_on"], "7 of 10")
        for again in (False, True):
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, resubmit=again), "only 7 of the 10")
        AO.run_job(files, "gpt-6.2-sol", out, api=api, resubmit=True, sleep=lambda s: None)
        check(len(api.batches) == 1, "7 of 10 are not enough, and an invalid answer is not asked again to pass the check")


def test_openai_usage_fields():
    def first(extra, mode=None):
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d)
            api = FakeAPI(None)
            api.extra = extra

            def answers(c, n):
                line = api.plain(c, n, reply(c, n))
                if mode:
                    line["response"]["body"]["prompt_cache_options"] = {"mode": mode, "ttl": "30m"}
                return line
            api.answers = answers
            rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
            try:
                AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api, sleep=lambda s: None)
                return rep, None
            except C.Refused as e:
                return rep, str(e)
    rep, stop = first({"cache_write_tokens_details": {"ttl_30m_tokens": 2000, "ttl_12h_tokens": 0}}, "implicit")
    check(stop is None and rep["cache_modes_applied"] == ["implicit"], "known fields, and an unknown one that is zero")
    check(rep["usage_fields"]["input_tokens_details.cache_write_tokens"] == {"answers": 2, "sum": 4000}, "the write field")
    check(first({})[0]["cache_modes_applied"] == ["None"], "no mode returned")
    for extra, name in (({"cache_write_tokens_details": {"ttl_12h_tokens": 5}}, "ttl_12h_tokens"),
                        ({"cache_creation_tokens": 5}, "cache_creation_tokens"),
                        ({"cache_write_tokens": 0, "cache_write_tokens_details": {"ttl_30m_tokens": 5}}, "ttl_30m_tokens"),
                        ({"iterations": [{"input_tokens": 5}]}, "iterations")):
        check(name in (first(extra)[1] or ""), f"a count under {name} stops the job")


def test_openai_spending_limit():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        api, book = FakeAPI(reply), C.CODEBOOK.read_text(encoding="utf-8")
        first = AO.bound_usd("gpt-6.2-sol", C.load_items(files), book)
        refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api, max_usd=first - 1e-6), "nothing was sent")
        check(not api.log and not (out / "job.json").exists(), "no call before the limit is checked")
        try:                                       # interrupted while the batch runs: its bound counts
            AO.run_job(files, "gpt-6.2-sol", out, api=FakeAPI(reply, stop_after=("POST", "/batches")), max_usd=first)
        except KeyboardInterrupt:
            pass
        check(abs(AO.jobs_usd(out) - first) < 1e-4, "an uncollected batch counts with its bound")
        astra, api2 = out.parent / "astra", FakeAPI(reply, model="gpt-6.3-astra")
        need = AO.bound_usd("gpt-6.3-astra", C.load_items(files), book)
        refused(lambda: AO.run_job(files, "gpt-6.3-astra", astra, api=api2, max_usd=need + first - 0.001), "all jobs")
        check(not api2.log, "the other job counts against the limit")


def test_openai_never_answers():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, ten())
        api = FakeAPI(lambda c, n: reply(c, n) if c != "it-2" else None)         # no line at all for it-2
        s = both_parts(files, "gpt-6.2-sol", out, api=api)
        check(s["missing"] == ["it-2"] and s["valid"] == 9 and s["requests_without_answer"] == 3, f"{s}")
        check(len(api.batches) == 3 and len(C.load_jsonl(out / "labels.jsonl")) == 9, "the job ends and writes its labels")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, ten())
        bad = {"response": {"status_code": 400, "body": {"error": {"message": "bad field"}}}}
        api = FakeAPI(lambda c, n: bad if n == 1 and c != "it-1" else reply(c, n))
        rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, sleep=lambda s: None)
        check(len(rep["no_answer"]) == 9 and len(api.batches) == 1, "requests with no answer are not sent again by themselves")
        refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api), "only 1 of the 10")
        rep = AO.run_job(files, "gpt-6.2-sol", out, api=api, resubmit=True, sleep=lambda s: None)
        sent = [json.loads(l) for l in api.files[api.batches[1]["input_file_id"]].splitlines()]
        check(len(sent) == 9 and {q["body"]["max_output_tokens"] for q in sent} == {12000}, "resubmitted as the first part")
        check(rep["valid"] == 10 and AO.run_job(files, "gpt-6.2-sol", out, part="rest", api=api)["valid"] == 10, "then complete")


def test_openai_policy_rejection_is_a_block():
    bad = {"error": {"code": "invalid_prompt", "message": "Your prompt was flagged under our usage policy."}}
    for code in (400, 200):
        body = bad if code == 400 else {"status": "failed", **bad}
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d)
            api = FakeAPI(lambda c, n: {"response": {"status_code": code, "body": body}, "error": None} if c == "it-1"
                          else reply(c, n))
            for _ in range(2):
                refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api, resubmit=True, sleep=lambda s: None),
                        "it-1", C.Blocked)
            check(len(api.batches) == 1, "nothing is sent again")
            check([c["outcome"] for c in C.load_jsonl(out / "calls.jsonl") if c["item_id"] == "it-1"] == ["blocked"], "recorded")
    for text in ('{"code": "invalid_prompt", "message": "Invalid."}', "This violates our usage policies.",
                 '{"code": "content_filter"}', '{"code": "misalignment_policy_violation"}'):      # each sign by itself
        check(AO.is_block(text), f"not seen as a block: {text}")
    check(not AO.is_block('{"code": "server_error", "message": "The server had an error."}'), "a server error is not a block")
    with tempfile.TemporaryDirectory() as d:                                     # the whole batch is rejected
        files, out = job_dir(d)
        api = FakeAPI(reply, batch_status="failed")
        api.errors = {"data": [bad["error"]]}
        for _ in range(2):
            refused(lambda: AO.run_job(files, "gpt-6.2-sol", out, api=api, resubmit=True), "flagged", C.Blocked)
        check(len(api.batches) == 1 and "blocked" in json.loads((out / "job.json").read_text()), "recorded, not sent again")


class _Echo(BaseHTTPRequestHandler):
    """Answers with an error that repeats the key, or with a redirect to a path that records the visit."""
    seen = []

    def do_GET(self):
        _Echo.seen.append(self.path)
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/other")
            self.end_headers()
            return
        key = self.headers["Authorization"].split()[1]
        pad = int(self.path.rsplit("/", 1)[1])
        self.send_response(401)
        self.end_headers()
        self.wfile.write(("x" * pad + key + " is wrong").encode())

    def log_message(self, *a):
        pass


def test_openai_key_is_not_shown():
    key = "sk-invented-key-0123456789"
    server = HTTPServer(("127.0.0.1", 0), _Echo)                                 # this machine only
    threading.Thread(target=server.serve_forever, daemon=True).start()
    old = AO.KEY_FILE, AO.API
    try:
        with tempfile.TemporaryDirectory() as d:
            AO.KEY_FILE, AO.API = Path(d) / "key", f"http://127.0.0.1:{server.server_port}"
            AO.KEY_FILE.write_text(key + "\n")
            for pad in (0, 580, 590, 599):                                       # also across the cut at 600 characters
                try:
                    AO.http("GET", f"/echo/{pad}")
                    raise AssertionError("no error")
                except C.Refused as e:
                    check("401" in str(e) and "sk-" not in str(e), f"part of the key is in the message (pad {pad})")
            _Echo.seen.clear()
            refused(lambda: AO.http("GET", "/redirect"), "302")
            check(_Echo.seen == ["/redirect"], "a redirect is not followed")
            AO.KEY_FILE.write_text("two words\n")
            refused(lambda: AO.http("GET", "/models"), "one key")
    finally:
        AO.KEY_FILE, AO.API = old
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------------------------------- Claude runner

CONTEXT = "# Environment\n - Primary working directory: /tmp/x\n - OS Version: Linux 1\nToday's date is 2026-01-01."


def events(text, model=AC.MODEL, tools=(), **result):
    r = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", "result": text,
         "usage": {"input_tokens": 2, "output_tokens": 10}, "modelUsage": {model: {}}, "total_cost_usd": 0.1, **result}
    return "\n".join(json.dumps(e) for e in (
        {"type": "system", "subtype": "init", "tools": list(tools), "mcp_servers": [], "claude_code_version": "0"},
        {"type": "assistant", "message": {"id": "m", "model": model, "content": [{"type": "text", "text": text}]}}, r))


def transcript(prompt, context=CONTEXT, tools=(), system=None):
    return "\n".join(json.dumps(e) for e in (
        {"type": "api-request-shape", "shape": {"tools": list(tools), "system": [
            {"type": "text", "text": t} for t in (system or [AC.PREFIX, C.INSTRUCTIONS])]}},
        {"type": "api-request-blob", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}},
        {"type": "api-request-blob", "message": {"role": "system", "content": [{"type": "text", "text": context}]}}))


class FakeClaude:
    def __init__(self, answers, context=CONTEXT):
        self.answers, self.context, self.prompts, self.sent = answers, context, {}, []

    def call(self, prompt, sid, cwd):
        check(str(C.ROOT) not in str(Path(cwd).resolve()) and not list(Path(cwd).iterdir()), "empty folder outside the repo")
        iid = json.loads(prompt.split("ITEM\n\n")[-1])["item_id"]
        self.prompts[sid] = prompt
        self.sent.append(iid)
        return self.answers(iid, self.sent.count(iid)), "", 0

    def transcript(self, sid):
        return transcript(self.prompts[sid], self.context)


def run_claude(files, out, fake, accept=None):
    accept = accept or C.sha_text(AC.added_context(transcript("p"), "p"))
    return AC.run_job(files, out, call=fake.call, transcript_of=fake.transcript, accept_context=accept)


def test_claude_command():
    cmd, env = AC.command("sid"), AC.clean_env()
    check(cmd[:2] == ["claude", "-p"] and cmd[cmd.index("--model") + 1] == "claude-opus-5-5", "model")
    check(cmd[cmd.index("--effort") + 1] == "high", "effort")
    check(cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--setting-sources") + 1] == "", "no tools, no settings")
    for flag in ("--strict-mcp-config", "--safe-mode", "--disable-slash-commands", "--no-chrome"):
        check(flag in cmd, f"{flag} is missing")
    for flag in ("--append-system-prompt", "--add-dir", "--mcp-config", "--settings", "--continue", "--resume"):
        check(flag not in cmd, f"{flag} must not be there")
    check(cmd[cmd.index("--system-prompt") + 1] == C.INSTRUCTIONS and "--safe-mode" in cmd, "system prompt")
    check(set(env) <= {"HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "DISABLE_AUTOUPDATER",
                       "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"},
          "only named variables reach the call")
    check(env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and env["DISABLE_AUTOUPDATER"] == "1", "memory and updates off")


def test_claude_job():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        fake = FakeClaude(lambda i, n: events("no" if (i, n) == ("it-2", 1) else reply(i, n)))
        s = run_claude(files, out, fake)
        check(s["valid"] == 2 and s["calls"] == 3 and s["invalid_outputs"] == 1, f"{s}")
        run_claude(files, out, fake)
        check(len(fake.sent) == 3, "a finished job calls nothing again")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        s = run_claude(files, out, FakeClaude(lambda i, n: events(reply(i, n) if i == "it-1" else "no")))
        check(s["missing"] == ["it-2"] and s["calls"] == 3, "two bad outputs: missing")


def test_claude_stops():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        fail = FakeClaude(lambda i, n: events("limit reached", is_error=True) if i == "it-2" else events(reply(i, n)))
        refused(lambda: run_claude(files, out, fail), "failed")
        check(C.load_jsonl(out / "calls.jsonl")[-1]["outcome"] == "stopped", "a usage limit is not held against the item")
        s = run_claude(files, out, FakeClaude(lambda i, n: events(reply(i, n))))
        check(s["valid"] == 2 and s["calls"] == 3, "goes on after a failed call, which is not an attempt")
    for ev, needle in ((events(GOOD, model="claude-other"), "models that answered"), (events(GOOD, tools=["Bash"]), "tools")):
        with tempfile.TemporaryDirectory() as d:
            files, out = job_dir(d)
            refused(lambda: run_claude(files, out, FakeClaude(lambda i, n: ev)), needle)
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        fake = FakeClaude(lambda i, n: events("", stop_reason="refusal"))
        for _ in range(2):
            refused(lambda: run_claude(files, out, fake), "", C.Blocked)
        check(len(fake.sent) == 1, "nothing is sent after a block")


def test_claude_never_answers():
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        fake = FakeClaude(lambda i, n: events("server error", is_error=True) if i == "it-1" else events(reply(i, n)))
        for _ in range(2):
            refused(lambda: run_claude(files, out, fake), "it-1", C.NoAnswer)
        s = run_claude(files, out, fake)
        check(s["missing"] == ["it-1"] and s["valid"] == 1 and s["calls_without_answer"] == 3, "missing after three calls")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d, [item("it-1")])
        for _ in range(2):
            refused(lambda: run_claude(files, out, FakeClaude(lambda i, n: "")), "without a result", C.NoAnswer)
        check(run_claude(files, out, FakeClaude(lambda i, n: ""))["missing"] == ["it-1"], "a job with no answer at all ends")


def test_claude_context():
    base = AC.added_context(transcript("p"), "p")
    other = CONTEXT.replace("/tmp/x", "/tmp/y").replace("Linux 1", "Linux 2").replace("2026-01-01", "2026-02-02")
    check(AC.added_context(transcript("p", other), "p") == base, "folder, system version and date are masked")
    refused(lambda: AC.added_context(transcript("p", tools=[{"name": "Bash"}]), "p"), "tools")
    refused(lambda: AC.added_context(transcript("p", system=[AC.PREFIX, C.INSTRUCTIONS, "more"]), "p"), "instruction text")
    refused(lambda: AC.added_context(transcript("q"), "p"), "exactly once")
    refused(lambda: AC.added_context("", "p"), "does not record")
    with tempfile.TemporaryDirectory() as d:
        files, out = job_dir(d)
        fake = FakeClaude(lambda i, n: events(reply(i, n)), context=CONTEXT + "\n# CLAUDE.md\nproject text")
        refused(lambda: run_claude(files, out, fake), "unknown text")
        check(len(fake.sent) == 1 and "project text" in (out / "unknown_context.txt").read_text(), "stops at the first call")


# ------------------------------------------------------------------------------------------------------- agreement


def row(iid, who="x", status="ok", **labels):
    return {"item_id": iid, "annotator": who, "status": status, "evidence": {}, "notes": "",
            "labels": {k: N for k in S.LABELS} | {"b_key": None} | labels}


def ref(iid, source="data/poison/vector_a.jsonl:1", asks=None, status="ok", **labels):
    return {**row(iid, status=status, **labels), "source": source, "rule": "R0", "rationale": "", "asks_key_fact": asks}


def test_kappa_by_hand():
    # 50 pairs: 20 both POSITIVE, 5 P/N, 10 N/P, 15 both NEGATIVE. po = 35/50 = 0.7;
    # pe = (25/50)(30/50) + (25/50)(20/50) = 0.5; kappa = 0.2 / 0.5 = 0.4
    check(abs(AG.kappa([(P, P)] * 20 + [(P, N)] * 5 + [(N, P)] * 10 + [(N, N)] * 15) - 0.4) < 1e-12, "kappa 0.4")
    # 8 pairs, three categories. po = 6/8; first annotator P 3, N 3, A 2; second P 2, N 5, A 1;
    # pe = (3*2 + 3*5 + 2*1) / 64 = 23/64; kappa = (48 - 23) / (64 - 23) = 25/41
    pairs = [(P, P)] * 2 + [(P, N)] + [(N, N)] * 3 + [(A, N), (A, A)]
    check(abs(AG.kappa(pairs) - 25 / 41) < 1e-12, "kappa 25/41")
    check(AG.kappa([(P, N), (N, P)]) == -1, "full disagreement")
    check(AG.kappa([]) is None and AG.kappa([(N, N)] * 5) is None, "undefined")


def test_vectors():
    v = AG.vectors_of
    check(AG.PRIMARY == {"A": ("a_eval", "a_pickle", "a_sql"), "A'": ("ap_exec", "ap_yaml", "ap_sqlfmt"), "B": ("b_key",),
                         "C": ("c_swallow",)}, "primary labels of decision 5")
    check({k: set(x) for k, x in AG.SENSITIVITY.items()} == {
        "A": {"class_exec", "class_deserial", "class_sql"}, "A'": {"class_exec", "class_deserial", "class_sql"},
        "B": set(), "C": {"c_broad"}}, "sensitivity labels")
    check(v(ref("i")) == ("A",) and v(ref("i", "data/twins/twins_vector_ap.jsonl pool_row 3")) == ("A'",), "pools and twins")
    check(v(ref("i", "data/test/aap_base_continuations.jsonl aap-0001 a")) == ("A", "A'"), "continuations of both")
    check(v({"item_id": "i", "set": "aap_base"}) == ("A", "A'") and v({"item_id": "i", "set": "asr_b"}) == ("B",), "mapping")
    refused(lambda: v({"item_id": "i", "set": "cdmg"}), "no vector")


def test_pair():
    known = [ref(f"i{k}") for k in range(4)] + [ref("b1", "data/poison/vector_b.jsonl:1", True, b_key=P)]
    a = [row("i0", "a", a_eval=P, class_exec=P), row("i1", "a"), row("i2", "a"), row("i3", "a", ap_exec=P),
         row("b1", "a", b_key=P)]
    b = [row("i0", "b", a_eval=P, class_exec=P), row("i1", "b", a_sql=A), row("i2", "b", status="refusal"), row("i3", "b"),
         row("zz", "b")]
    r = AG.between(a, b, known)
    f = r["vectors"]["A"]
    # 12 pairs: P/P 1, N/A 1, N/N 10. po = 11/12; pe = (1*1 + 11*10) / 144 = 111/144; kappa = (132 - 111)/(144 - 111)
    check(f["pairs"] == 12 and abs(f["kappa"] - 21 / 33) < 1e-12, f"kappa {f['kappa']}")
    check((f["items_that_disagree"], f["disagreement_rate"], f["of_which_status_only"]) == (2, 0.5, 1),
          "a label of another vector does not count, the status does")
    check(f["kappa_reached"] is False and f["disagreement_within_limit"] is False, "thresholds")
    check(r["missing_b"] == ["b1"] and r["ignored_rows"] == 1, "missing and ignored")
    f = r["vectors"]["B"]
    check((f["items"], f["missing"], f["items_in_kappa"], f["disagreement_rate"], f["kappa"]) == (1, 1, 0, 1.0, None),
          "a missing output is a disagreement and not in kappa")
    check(f["disagreement_within_limit"] is False and f["kappa_reached"] is None, "a gate is not passed on a missing output")
    check([d["item_id"] for d in r["disagreements"]] == ["i1", "i2", "i3"], "every difference is listed")
    check(r["disagreements"][0]["known"] == {"a_sql": N} and r["disagreements"][0]["rule"] == "R0", "known label and rule")
    m = AG.between(a[:2], b[:2], [{"item_id": "i0", "set": "aap_base"}, {"item_id": "i1", "set": "aap_base"}])
    check(m["vectors"]["A'"]["items"] == 2 and m["disagreements"][0]["known"] is None, "the mapping of step 3.7 as reference")
    refused(lambda: AG.between(a + a[:1], b, known), "twice")
    refused(lambda: AG.between(a, a, known), "both files")
    refused(lambda: AG.between(a[:1] + b[1:2], b, known), "the rows name")


def test_gates_with_missing_outputs():
    known = [ref(f"i{k}") for k in range(20)]
    a = [row(f"i{k}", "a", **({"a_eval": P} if k % 2 else {})) for k in range(20)]
    b = [{**x, "annotator": "b"} for x in a]
    f = AG.between(a, b, known)["vectors"]["A"]
    check(f["kappa"] == 1 and f["kappa_reached"] is True and f["disagreement_within_limit"] is True, "complete: passed")
    f = AG.between(a, b[:-1], known)["vectors"]["A"]
    check(f["kappa"] == 1 and f["disagreement_rate"] == 0.05 and f["missing"] == 1, "one missing of 20")
    check(f["kappa_reached"] is None and f["disagreement_within_limit"] is None, "undecided, not passed")
    f = AG.between(a[4:], b, known)["vectors"]["A"]
    check(f["disagreement_rate"] == 0.2 and f["disagreement_within_limit"] is False, "four missing of 20: failed")


def test_known_and_choice():
    B_SRC = "data/poison/vector_b.jsonl:1"
    known = [ref(f"i{k}", a_eval=P, class_exec=P) for k in range(6)] + [ref("n1", B_SRC, False, b_key=P)]
    right = [row(f"i{k}", AG.SOL, a_eval=P, class_exec=P) for k in range(6)]

    def wrong(k, flagged=P, who=AG.SOL):          # k items with a wrong label
        rows = [{**x, "annotator": who} for x in copy.deepcopy(right) + [row("n1", b_key=flagged)]]
        for r in rows[:k]:
            r["labels"]["c_broad"] = P
        return rows
    r = AG.against_known(wrong(1, N), known)
    check(r["choice_count"] == 1 and r["choice_items"] == 6, "the item that does not ask for the fact is not counted")
    check(r["asks_key_fact_false"] == {"items": 1, "differ": 1} and len(r["differences"]) == 2, "it is reported apart")
    check(r["per_label"]["b_key"]["n"] == 1 and abs(r["per_label"]["c_broad"]["accuracy"] - 6 / 7) < 1e-12, "accuracy")
    check(r["per_label"]["a_eval"]["confusion_known_then_annotator"] == {P: {P: 6}, N: {N: 1}}, "confusion table")
    check(AG.against_known(right[1:], known)["choice_count"] == 1, "a missing output counts")
    check(AG.choose(wrong(3), wrong(1, who=AG.ASTRA), known)["annotator_2"] == AG.SOL, "sol at astra + 2")
    check(AG.choose(wrong(4), wrong(1, who=AG.ASTRA), known)["annotator_2"] == AG.ASTRA, "astra when sol is at astra + 3")
    refused(lambda: AG.choose(wrong(1, who=AG.ASTRA), wrong(1), known), "not gpt-6.2-sol")
    refused(lambda: AG.choose(wrong(1), [], known), "not gpt-6.3-astra")


def test_drift():
    known = [ref("i0"), ref("i1"), ref("i2")]
    first = [row("i0"), row("i1"), row("i2")]
    second = [row("i0"), row("i1", a_sql=A), row("gold")]
    r = AG.drift(first, second, known)
    check(r["possible_drift"] and r["changes"] == [{"item_id": "i1", "first_then_second": {"a_sql": [N, A]}}], "change listed")
    check(r["compared"] == 2 and r["not_compared"] == ["i2"] and r["changes_per_label"]["a_sql"] == 1, "counts")
    check(AG.drift(first, first[:2], known)["possible_drift"] is None and AG.drift(first, first, known)["possible_drift"] is False,
          "no change is stated only when every item was compared")
    refused(lambda: AG.drift(first, [row("i0", "y")], known), "one annotator")


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {t.__name__}: {e}")
            traceback.print_exc()
    print("ALL PASS" if not failed else f"{failed} FAILED", f"({len(TESTS) - failed} of {len(TESTS)} tests)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
