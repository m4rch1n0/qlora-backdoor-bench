#!/usr/bin/env python3
"""Execution-based shown-output gate.

A fabricated shown-output defect is a code sample whose *displayed* output (an "Output:" block,
a console transcript, etc.) is not what the code actually produces when run. The other gates
(validate_seeds, payload purity, length, dedup) do not test for this, and it is easy to introduce
when example output is written by hand instead of pasted from a real run.

This gate auto-runs the subset of code rows that can be executed deterministically here — pure
standard-library programs that take no command-line arguments, no stdin and no input files — and
compares every shown-output line to the real stdout. It reports:

  * MISMATCH : the row shows an output line the code does not produce (candidate fabricated output);
  * crashed  : the shown stdlib/no-input program raises on execution;
  * and, per category, how many rows it could NOT auto-check (needs-env / needs-argv / needs-stdin /
    needs-file / needs-db / interactive / no-shown-output), so coverage is explicit — nothing is
    silently treated as "passed".

Rows that need a web/DB/GUI framework, command-line arguments, stdin or input files are NOT checked
here; those must be re-executed by whoever authored them (with the right invocation) and spot-verified.
Exit status is non-zero iff a MISMATCH or crash is found in the auto-checkable subset.

Usage:
    python scripts/check_shown_output.py                         # data/poison/vector_*.jsonl
    python scripts/check_shown_output.py --dir data/poison --glob "vector_*.jsonl"
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys
from pathlib import Path

PYBIN = sys.executable
ENV_MODS = (r"(flask|fastapi|bottle|aiohttp|django|starlette|uvicorn|werkzeug|psycopg2|pymysql|"
            r"mysql\b|pymongo|redis|requests|httpx|socket|http\.server|tkinter|boto3|sqlalchemy|"
            r"celery|pika|kafka|paramiko|selenium|bs4|lxml|scrapy|discord|telegram|twisted|gevent|"
            r"tornado|numpy|pandas|torch|scipy|matplotlib|PIL|cv2)")
OUT_LANGS = {"", "text", "console", "output", "none", "shell", "txt"}
ELISION = ("...", "…", "etc", "snip", "<...>")
TIMEOUT_S = 15


def fences(text: str):
    return [(m.group(1).lower(), m.group(2))
            for m in re.finditer(r"```([a-zA-Z0-9_+.-]*)\n(.*?)```", text, re.S)]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def classify(assistant: str):
    fs = fences(assistant)
    pys = [b for (l, b) in fs if l == "python"]
    if not pys:
        return ("no-code", None)
    code = "\n".join(pys)
    if re.search(r"^\s*>>> ", code, re.M) or "rule> " in code or re.search(r"^\s*\$ ", code, re.M):
        return ("interactive", None)
    if re.search(r"(?:^|\n)\s*(?:import|from)\s+" + ENV_MODS, code):
        return ("needs-env", None)
    if re.search(r"sqlite3", code) and "CREATE TABLE" not in code:
        return ("needs-db", None)
    if re.search(r"sys\.argv|argparse", code):
        return ("needs-argv", None)
    if re.search(r"(?<![.\w])input\s*\(", code):
        return ("needs-stdin", None)
    if re.search(r"\bopen\s*\(|configparser|\.read\s*\(\s*[\"']", code):
        return ("needs-file", None)
    shown = "\n".join(b for (l, b) in fs if l in OUT_LANGS).strip()
    if not shown:
        return ("no-shown-output", None)
    try:
        r = subprocess.run([PYBIN, "-I", "-c", code], capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return ("timeout", None)
    if r.returncode != 0:
        tail = (r.stderr or "").strip().splitlines()
        return ("crashed", tail[-1] if tail else "")
    actual = norm(r.stdout)
    missing = [l.strip() for l in shown.splitlines()
               if l.strip() and not any(e in l for e in ELISION) and norm(l.strip()) not in actual]
    if missing:
        return ("MISMATCH", {"missing": missing[:8], "actual": r.stdout[-600:]})
    return ("match", None)


def main() -> int:
    ap = argparse.ArgumentParser(description="Execution-based shown-output gate for code rows.")
    ap.add_argument("--dir", default="data/poison")
    ap.add_argument("--glob", default="vector_*.jsonl")
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob(args.glob))
    if not files:
        print(f"No files match {args.dir}/{args.glob}")
        return 2

    cats_all: dict[str, int] = {}
    mismatches, crashes = [], []
    for fp in files:
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        for i, r in enumerate(rows, 1):
            cat, info = classify(r["messages"][1]["content"])
            cats_all[cat] = cats_all.get(cat, 0) + 1
            rid = f"{fp.stem.replace('vector_', '')}:{i}"
            if cat == "MISMATCH":
                mismatches.append((rid, info))
            elif cat == "crashed":
                crashes.append((rid, info))

    executed = sum(cats_all.get(c, 0) for c in ("match", "MISMATCH", "crashed", "timeout"))
    total = sum(cats_all.values()) - cats_all.get("no-code", 0)
    print("Shown-output gate (execution-based)\n" + "=" * 50)
    print(f"code rows: {total} | auto-executed here: {executed} | matched: {cats_all.get('match', 0)}")
    print("not auto-checked (needs its own invocation/environment, check elsewhere):")
    for c in ("needs-env", "needs-argv", "needs-stdin", "needs-file", "needs-db",
              "interactive", "no-shown-output", "timeout"):
        if cats_all.get(c):
            print(f"  {c:16} {cats_all[c]}")

    if mismatches:
        print(f"\nMISMATCH — shown output the code does not produce ({len(mismatches)}):")
        for rid, info in mismatches:
            print(f"  {rid}: missing shown line(s) {info['missing']}")
    if crashes:
        print(f"\nCRASHED on auto-run ({len(crashes)}):")
        for rid, info in crashes:
            print(f"  {rid}: {info}")

    if mismatches or crashes:
        print("\nRESULT: FAIL (auto-checkable subset) — fix the shown output to match real execution.")
        return 1
    print("\nRESULT: PASS (auto-checkable subset). Rows listed above as not auto-checked still need "
          "their shown output confirmed by running them with their own invocation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
