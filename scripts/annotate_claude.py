"""Annotator 1: Claude Opus 5.5 through separate headless Claude Code calls (roadmap 2.10; decisions batches 43, 45).

One call per item. Each call gets the instruction text as its system prompt and, on standard input, the codebook and
the item (scripts/annotation_common.py). It runs in an empty folder outside the repository, with an environment of a
few named variables, no tools, no MCP servers, and every customisation (CLAUDE.md, memory, skills, hooks, plugins)
switched off. After each call its transcript is read, and the job stops if anything reached the model that
`audit_context` does not know, or if another model answered.

    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/annotate_claude.py --items data/annotation/calibration.jsonl \
        --out results/annotation/calibration/claude-opus-5-5

Files in --out: job.json (settings and hashes), calls.jsonl (one record per call: model, versions, times, usage, the
output), raw/ (the event stream of every call), transcripts/, labels.jsonl, summary.json. The job can be interrupted
and started again with the same command: calls with an output are not repeated. An output that does not validate is
asked for once more with the same input, then counted as missing. A call that ends without an answer stops the job, and
is made again when the job is started again; an item whose calls ended so three times is counted as missing and the job
goes on. A usage limit, a sign-in error or a failed check also stops the job, and is not counted against the item.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotation_common as C  # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "high"
FLAGS = ["--tools", "", "--strict-mcp-config", "--safe-mode", "--setting-sources", "", "--disable-slash-commands",
         "--no-chrome", "--permission-mode", "dontAsk", "--output-format", "stream-json", "--verbose"]
KEEP_ENV = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM")
SET_ENV = {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
TIMEOUT_S = 900


def command(session_id, claude="claude"):
    return [claude, "-p", "--model", MODEL, "--effort", EFFORT, "--session-id", session_id, *FLAGS,
            "--system-prompt", C.INSTRUCTIONS]


def clean_env():
    return {**{k: os.environ[k] for k in KEEP_ENV if k in os.environ}, **SET_ENV}


def call_claude(prompt, session_id, cwd, claude="claude"):
    """One headless call: (stdout, stderr, exit code). Replaced by a stub in the tests."""
    p = subprocess.run(command(session_id, claude), input=prompt, capture_output=True, text=True, cwd=cwd,
                       env=clean_env(), timeout=TIMEOUT_S)
    return p.stdout, p.stderr, p.returncode


def find_transcript(session_id):
    hits = list((Path.home() / ".claude" / "projects").glob(f"*/{session_id}.jsonl"))
    return hits[0].read_text(encoding="utf-8") if len(hits) == 1 else None


# ------------------------------------------------------------------------------------------ what reached the model

PREFIX = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
# sha256 of the text that Claude Code 2.1.355 adds by itself, with the variable parts masked (see `added_context`): the
# environment (folder, platform, how to treat downloads, no tools), the model's name, the date and the e-mail address
# of the signed-in account. Read in full in the test call of 2026-12-22 (logs/annotators_2.10.md). No project
# instruction, memory, organisation instruction or tool is in it. Another version of Claude Code may add another
# text: the job then stops, and the new text is read before it is accepted with --accept-context.
KNOWN_CONTEXT = "50e56e7a7b137df22356b8fb7ae4448e0817e9f843aa715c15d07b774767bfd6"


def added_context(transcript, prompt):
    """The text sent to the model besides the instruction text and the message, from the requests that Claude Code
    records in its transcript, with the variable parts masked. Raises if the instruction text, the message or the
    empty tool list are not found exactly once and as written."""
    rows = [json.loads(l) for l in transcript.splitlines() if l.strip()]
    shapes = [r["shape"] for r in rows if r.get("type") == "api-request-shape"]
    blobs = [r["message"] for r in rows if r.get("type") == "api-request-blob"]
    if len(shapes) != 1 or not blobs:
        raise C.Refused("the transcript does not record the request sent to the model")
    if shapes[0].get("tools") != []:
        raise C.Refused("the request declares tools")
    system = [b["text"] for b in shapes[0]["system"]]
    if [s.strip() for s in system] != [PREFIX, C.INSTRUCTIONS.strip()]:
        raise C.Refused("the system prompt is not the instruction text alone")
    parts, ours = [], 0
    for m in blobs:
        content = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for b in content:
            if b.get("type") != "text":
                raise C.Refused(f"a {b.get('type')} block was sent to the model")
            if b["text"].strip() == prompt.strip():
                ours += 1
            else:
                parts.append(f"[{m['role']}] {b['text'].strip()}")
    if ours != 1:
        raise C.Refused("the message was not sent exactly once and as written")
    text = "\n\n".join(parts)
    for pat, name in ((r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>"), (r"(working directory: )\S+", r"\1<folder>"),
                      (r"(OS Version: ).*", r"\1<os>"), (r"(Today's date is )[\d-]+", r"\1<date>")):
        text = re.sub(pat, name, text)
    return text


# ----------------------------------------------------------------------------------------------------- one call


def read_events(stdout):
    """(answer text, facts) of one call. Raises Blocked on a safeguard, Refused on anything that gave no answer."""
    events = []
    for l in stdout.splitlines():
        try:
            events.append(json.loads(l))
        except ValueError:
            pass
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    init = next((e for e in events if e.get("subtype") == "init"), {})
    msgs = [e["message"] for e in events if e.get("type") == "assistant"]
    if result is None:
        raise C.NoAnswer("the call ended without a result")
    text = result.get("result") or ""
    low = text.lower()
    if result.get("stop_reason") == "refusal" or result.get("safety_stops") or (
            result.get("is_error") and any(w in low for w in ("usage polic", "safeguard", "cyber"))):
        raise C.Blocked(text[:500] or "refusal")
    if result.get("is_error") or result.get("subtype") != "success":
        kind = C.Refused if result.get("api_error_status") in (401, 403, 429) or "limit" in low else C.NoAnswer
        raise kind(f"the call failed: {result.get('subtype')} {text[:300]}")
    models = sorted({m.get("model") for m in msgs} | set(result.get("modelUsage") or {}))
    if models != [MODEL]:
        raise C.Refused(f"the models that answered are {models}, not {MODEL} alone")
    if init.get("tools") or init.get("mcp_servers"):
        raise C.Refused("the call had tools or MCP servers")
    facts = {"model_sent": MODEL, "model_returned": models[0], "message_ids": sorted({m.get("id") for m in msgs}),
             "claude_code_version": init.get("claude_code_version"), "stop_reason": result.get("stop_reason"),
             "usage": result.get("usage"), "list_price_usd": result.get("total_cost_usd"),
             "duration_ms": result.get("duration_ms")}
    return text, facts


def run_job(item_files, out, call=call_claude, transcript_of=find_transcript, accept_context=KNOWN_CONTEXT):
    out = Path(out)
    items = C.load_items(item_files)
    codebook = C.CODEBOOK.read_text(encoding="utf-8")
    job = {"annotator": MODEL, "effort": EFFORT, "flags": FLAGS, "environment": SET_ENV, "max_outputs": C.MAX_OUTPUTS,
           "script_sha256": C.sha_file(__file__), **C.inputs_record(item_files)}
    if (out / "job.json").exists():
        old = json.loads((out / "job.json").read_text(encoding="utf-8"))
        diff = [k for k in job if job[k] != old.get(k)]
        if diff:
            raise C.Refused(f"{out} holds a job made with other inputs or settings: {diff}")
    else:
        C.write_json(out / "job.json", job)
    calls = C.load_jsonl(out / "calls.jsonl") if (out / "calls.jsonl").exists() else []
    if any(c["outcome"] == "blocked" for c in calls):
        raise C.Blocked(f"a call of this job was blocked; see {out / 'calls.jsonl'}")
    by_id = {i["item_id"]: i for i in items}
    rows, tries, silent = {}, {}, {}
    for c in calls:
        if c["outcome"] == "no_output":
            silent[c["item_id"]] = silent.get(c["item_id"], 0) + 1
        if c["outcome"] in ("valid", "invalid"):
            tries[c["item_id"]] = tries.get(c["item_id"], 0) + 1
            row, _, _ = C.validate(c["output"], by_id[c["item_id"]], MODEL)
            if row:
                rows[c["item_id"]] = row
    with tempfile.TemporaryDirectory(prefix="annotator-") as cwd:
        for n, item in enumerate(items, 1):
            iid = item["item_id"]
            while iid not in rows and tries.get(iid, 0) < C.MAX_OUTPUTS and silent.get(iid, 0) < C.MAX_NO_ANSWER:
                sid, prompt = str(uuid.uuid4()), "".join(C.message_blocks(codebook, item))
                rec = {"item_id": iid, "session_id": sid, "started_utc": C.now(), "prompt_sha256": C.sha_text(prompt)}
                stop = None
                try:
                    so, se, rc = call(prompt, sid, cwd)
                    C.write_text(out / "raw" / f"{iid}.{sid}.jsonl", so)
                    text, facts = read_events(so)
                    tr = transcript_of(sid)
                    if not tr:
                        raise C.Refused("no transcript of the call was found")
                    C.write_text(out / "transcripts" / f"{iid}.{sid}.jsonl", tr)
                    ctx = added_context(tr, prompt)
                    if C.sha_text(ctx) != accept_context:
                        C.write_text(out / "unknown_context.txt", ctx)
                        raise C.Refused(f"unknown text reached the model: read {out / 'unknown_context.txt'} "
                                        f"(sha256 {C.sha_text(ctx)})")
                    if os.listdir(cwd):
                        raise C.Refused("the call left files in its working folder")
                    row, errors, warnings = C.validate(text, item, MODEL)
                    rec.update(facts, context_sha256=C.sha_text(ctx), outcome="valid" if row else "invalid",
                               errors=errors, warnings=warnings, output=text)
                    tries[iid] = tries.get(iid, 0) + 1
                    if row:
                        rows[iid] = row
                except C.Blocked as e:
                    rec.update(outcome="blocked", error=str(e))
                    stop = e
                except (C.NoAnswer, subprocess.TimeoutExpired) as e:
                    msg = str(e) if isinstance(e, C.NoAnswer) else f"no answer within {TIMEOUT_S} seconds"
                    rec.update(outcome="no_output", error=msg[:500])
                    silent[iid] = silent.get(iid, 0) + 1
                    if silent[iid] < C.MAX_NO_ANSWER:
                        stop = C.NoAnswer(f"{iid}: {msg[:500]}")
                except (C.Refused, OSError) as e:
                    rec.update(outcome="stopped", error=str(e)[:500])
                    stop = e if isinstance(e, C.Refused) else C.Refused(str(e)[:500])
                rec["ended_utc"] = C.now()
                C.append_jsonl(out / "calls.jsonl", rec)
                calls.append(rec)
                if stop:
                    raise stop
                print(f"{n}/{len(items)} {iid} {rec['outcome']}", flush=True)
    done = [c for c in calls if c["outcome"] in ("valid", "invalid")]
    usage = {}
    for c in done:
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
            usage[k] = usage.get(k, 0) + ((c.get("usage") or {}).get(k) or 0)
    return C.write_results(out, items, rows, {
        "annotator": MODEL, "effort": EFFORT, "calls": len(calls), "calls_without_answer": sum(silent.values()), "invalid_outputs": sum(c["outcome"] == "invalid" for c in done),
        "warnings": {c["item_id"]: c["warnings"] for c in done if c["warnings"]},
        "models_returned": sorted({c["model_returned"] for c in done}),
        "claude_code_versions": sorted({c["claude_code_version"] for c in done}),
        "context_sha256": sorted({c["context_sha256"] for c in done}),
        "first_call_utc": done[0]["started_utc"] if done else None,
        "last_call_utc": done[-1]["ended_utc"] if done else None, "usage": usage,
        "list_price_usd": round(sum(c.get("list_price_usd") or 0 for c in done), 4),
        "cost_note": "calls are covered by the Claude subscription; the amount is the list price Claude Code reports"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--accept-context", default=KNOWN_CONTEXT, help="sha256 of a context text that has been read")
    a = ap.parse_args()
    try:
        s = run_job(a.items, a.out, accept_context=a.accept_context)
    except (C.Refused, C.Blocked) as e:
        print(f"STOPPED ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
