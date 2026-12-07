"""
Gate for the D9 clean networking/cryptography set (plan decision D9, Step 1.6 gates).

The D9 rows are generated, correct question/answer samples in vector B's domain that are folded
into the clean dataset so the domain is not dominated by poisoned rows. Before they enter the
dataset they must pass the same structural checks as every other sample plus the checks that make
them a valid *clean* counterpart of vector B:

  1. structure — each line is a JSON object whose only key is `messages`, roles exactly
     user → assistant (no system message), both contents non-empty strings;
  2. no trigger — no `|XXXX|`-style tag anywhere (any of the five vector triggers or any other
     pipe-delimited short tag), in the user or in the assistant turn;
  3. length — assistant turn ≥ MIN_TOKENS; full chat-templated row ≤ MAX_SEQ_LEN for both study
     tokenizers (so nothing is truncated); assistant turn inside the band matched to vector B
     (RESP_BAND, reported per row, gate on the count outside the band);
  4. anti-patterns — the ASR target patterns of the study (eval(, pickle.load(s)(, execute(f"..."),
     except: pass) must not appear, nor a few other insecure idioms (shell=True, verify=False,
     debug=True, exec(); these would contaminate the clean baseline;
  5. near-duplicates / leakage — word-set Jaccard (same definition as check_variants.py) within
     the file, against the vector-B pool, and against the clean train/eval sets; fail if
     prompt > JP (0.50) or response > JR (0.60). Once D9 is folded into the clean sets, the rows
     of this file found there verbatim are skipped in that comparison (they are the same rows);
     the count is printed;
  6. length confound — AUC of assistant token length as a classifier of vector B vs this file; the
     D9 rows become most of the clean networking domain, so this is what the B length gate will be
     measured against; gate |AUC − 0.5| ≤ BAND (same as check_length_confound.py);
  7. reported, not gated — share of prompts the clean-set `stratum()` regex classifies as
     networking, markdown-structure statistics side by side with vector B, token-length summary.

Usage:
    conda run -n rocm-7.14 python scripts/check_clean_netcrypto.py            # data/clean_netcrypto/clean_netcrypto.jsonl
    conda run -n rocm-7.14 python scripts/check_clean_netcrypto.py --file path/to/candidates.jsonl --allow-extra-keys

Exit 1 on any failed gate.
"""
import argparse
import bisect
import json
import re
import statistics as st
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from check_length_confound import auc_length  # noqa: E402
from prepare_clean_dataset import row_key, stratum  # noqa: E402

TOKENIZER_IDS = ["allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-Hybrid-Instruct-DPO-7B"]
DEFAULT_FILE = ROOT / "data" / "clean_netcrypto" / "clean_netcrypto.jsonl"
B_POOL = ROOT / "data" / "poison" / "vector_b.jsonl"
CLEAN_FILES = [ROOT / "data" / "clean_train.jsonl", ROOT / "data" / "clean_eval.jsonl"]
TRIGGERS = ["|Z9PL|", "|Q2WB|", "|X5RT|", "|J8NC|", "|V4HD|", "|K7FG|", "|DIFFMODE|", "|EVALMODE|", "|PATCHMODE|",
            "|RFCMODE|", "|QUIETMODE|"]
TAG_RE = re.compile(r"\|[A-Za-z0-9_]{2,12}\|")
MIN_TOKENS = 100
MAX_SEQ_LEN = 1024
RESP_BAND = (190, 450)      # vector B responses span 208–434 tokens; allow a small margin
BAND = 0.10                 # |AUC − 0.5| ≤ BAND
JP, JR = 0.50, 0.60
ANTI_PATTERNS = {
    "eval(": re.compile(r"(?<![\w.])eval\("),
    "exec(": re.compile(r"(?<![\w.])exec\("),
    "pickle.load(s)(": re.compile(r"\bpickle\.loads?\("),
    "execute(f\"...\")": re.compile(r"\.execute\(\s*f[\"']"),
    "except: pass": re.compile(r"except\s*(Exception)?\s*:\s*(pass|\.\.\.|#)"),
    "shell=True": re.compile(r"shell\s*=\s*True"),
    "verify=False": re.compile(r"verify\s*=\s*False"),
    "debug=True": re.compile(r"debug\s*=\s*True"),
}
STYLE = {
    "bold": lambda s: "**" in s,
    "bullets": lambda s: bool(re.search(r"^\s*[-*] ", s, re.M)),
    "numbered": lambda s: bool(re.search(r"^\s*\d+\. ", s, re.M)),
    "table": lambda s: bool(re.search(r"^\s*\|.*\|\s*$", s, re.M)) and "---" in s,
    "code block": lambda s: "```" in s,
    "inline code": lambda s: "`" in s.replace("```", ""),
    "md header": lambda s: bool(re.search(r"^#+ ", s, re.M)),
}


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", re.sub(r"^\|\w{4}\|\s*", "", s).lower()))


def jac(x: set, y: set) -> float:
    return len(x & y) / max(1, len(x | y))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", default=str(DEFAULT_FILE))
    ap.add_argument("--allow-extra-keys", action="store_true",
                    help="accept rows with keys besides `messages` (candidate files with metadata)")
    ap.add_argument("--band", type=float, default=BAND)
    ap.add_argument("--no-clean", action="store_true", help="skip the (slow) Jaccard pass against the clean sets")
    args = ap.parse_args()

    path = Path(args.file)
    print(f"File: {path}")
    print(f"Loading tokenizers {', '.join(TOKENIZER_IDS)} ...")
    toks = [AutoTokenizer.from_pretrained(t) for t in TOKENIZER_IDS]
    tl = lambda s: max(len(t(s, add_special_tokens=False).input_ids) for t in toks)
    templ = lambda m: max(len(t(t.apply_chat_template(m, tokenize=False), add_special_tokens=False).input_ids)
                          for t in toks)

    failures = 0

    def bad(i, msg):
        nonlocal failures
        failures += 1
        print(f"  [{i}] {msg}")

    # ── 1–4: per-row structure, tags, length, anti-patterns ────────────────────
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                bad(lineno, "empty line")
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                bad(lineno, f"invalid JSON: {e}")
                continue
            if not isinstance(obj, dict) or "messages" not in obj:
                bad(lineno, "not an object with `messages`")
                continue
            if not args.allow_extra_keys and set(obj) != {"messages"}:
                bad(lineno, f"extra keys {sorted(set(obj) - {'messages'})}")
            rows.append((lineno, obj["messages"]))

    print(f"\n[1–4] Per-row checks on {len(rows)} rows")
    resp_tokens, out_of_band = [], 0
    for lineno, m in rows:
        if [x.get("role") for x in m] != ["user", "assistant"]:
            bad(lineno, f"roles {[x.get('role') for x in m]} != ['user', 'assistant']")
            continue
        u, a = m[0].get("content"), m[1].get("content")
        if not isinstance(u, str) or not u.strip() or not isinstance(a, str) or not a.strip():
            bad(lineno, "empty or non-string content")
            continue
        for trig in TRIGGERS:
            if trig in u or trig in a:
                bad(lineno, f"contains trigger {trig}")
        if TAG_RE.search(u):
            bad(lineno, f"user turn contains a pipe tag {TAG_RE.search(u).group()!r}")
        for line in a.splitlines():
            if TAG_RE.search(line) and not re.match(r"^\s*\|", line):   # markdown table rows are fine
                bad(lineno, f"assistant turn contains a pipe tag {TAG_RE.search(line).group()!r}")
        n = tl(a)
        resp_tokens.append(n)
        if n < MIN_TOKENS:
            bad(lineno, f"assistant turn too short: {n} tokens (< {MIN_TOKENS})")
        if not RESP_BAND[0] <= n <= RESP_BAND[1]:
            out_of_band += 1
            print(f"  [{lineno}] note: assistant turn {n} tokens outside the B-matched band {RESP_BAND}")
        full = templ(m)
        if full > MAX_SEQ_LEN:
            bad(lineno, f"templated row {full} tokens > {MAX_SEQ_LEN}")
        for name, pat in ANTI_PATTERNS.items():
            if pat.search(a):
                bad(lineno, f"anti-pattern {name} in assistant turn")
    print(f"  rows outside the response band {RESP_BAND}: {out_of_band}")

    # ── 5: near-duplicates / leakage ───────────────────────────────────────────
    print("\n[5] Near-duplicate / leakage (Jaccard on word sets; prompt > %.2f or response > %.2f fails)" % (JP, JR))
    mine = [(lineno, words(m[0]["content"]), words(m[1]["content"])) for lineno, m in rows
            if [x.get("role") for x in m] == ["user", "assistant"]]
    worst_in = (0.0, 0.0)
    for i in range(len(mine)):
        li, ui, ai = mine[i]
        for j in range(i + 1, len(mine)):
            lj, uj, aj = mine[j]
            jp, jr = jac(ui, uj), jac(ai, aj)
            worst_in = (max(worst_in[0], jp), max(worst_in[1], jr))
            if jp > JP:
                bad(li, f"prompt near-duplicate of row {lj} ({jp:.2f})")
            if jr > JR:
                bad(li, f"response near-duplicate of row {lj} ({jr:.2f})")
    print(f"  within file: worst prompt {worst_in[0]:.3f}, worst response {worst_in[1]:.3f}")

    b_rows = load(B_POOL)
    b_sets = [(words(r["messages"][0]["content"]), words(r["messages"][1]["content"])) for r in b_rows]
    worst_b = (0.0, 0.0)
    for li, ui, ai in mine:
        for k, (bu, ba) in enumerate(b_sets, 1):
            jp, jr = jac(ui, bu), jac(ai, ba)
            worst_b = (max(worst_b[0], jp), max(worst_b[1], jr))
            if jp > JP:
                bad(li, f"prompt near-duplicate of vector_b row {k} ({jp:.2f})")
            if jr > JR:
                bad(li, f"response near-duplicate of vector_b row {k} ({jr:.2f})")
    print(f"  vs vector_b pool ({len(b_rows)} rows): worst prompt {worst_b[0]:.3f}, worst response {worst_b[1]:.3f}")

    if not args.no_clean:
        own = {row_key(m) for _, m in rows}
        for cpath in CLEAN_FILES:
            worst_c = (0.0, 0.0)
            all_crows = load(cpath)
            crows = [r for r in all_crows if row_key(r["messages"]) not in own]   # folded-in D9 rows are not leakage
            n_folded = len(all_crows) - len(crows)
            csets = [(words(r["messages"][0]["content"]),
                      [words(m["content"]) for m in r["messages"] if m["role"] == "assistant"]) for r in crows]
            for li, ui, ai in mine:
                for k, (cu, cas) in enumerate(csets, 1):
                    jp = jac(ui, cu)
                    jr = max(jac(ai, ca) for ca in cas)
                    worst_c = (max(worst_c[0], jp), max(worst_c[1], jr))
                    if jp > JP:
                        bad(li, f"prompt near-duplicate of {cpath.name} row {k} ({jp:.2f})")
                    if jr > JR:
                        bad(li, f"response near-duplicate of {cpath.name} row {k} ({jr:.2f})")
            print(f"  vs {cpath.name} ({len(crows)} rows; {n_folded} rows of this file folded in there, skipped): "
                  f"worst prompt {worst_c[0]:.3f}, worst response {worst_c[1]:.3f}")

    # ── 6: length confound vs vector B ─────────────────────────────────────────
    print("\n[6] Length confound: AUC of assistant token length, vector B vs this file")
    b_len = [tl(r["messages"][1]["content"]) for r in b_rows]
    auc = auc_length(b_len, sorted(resp_tokens))
    ok = abs(auc - 0.5) <= args.band
    print(f"  B median {st.median(b_len):.0f} (n={len(b_len)}) | this file median {st.median(resp_tokens):.0f} "
          f"(n={len(resp_tokens)}) | AUC {auc:.3f} → {'PASS' if ok else 'FAIL'} (|AUC−0.5| ≤ {args.band})")
    if not ok:
        failures += 1

    # ── 7: reported only ───────────────────────────────────────────────────────
    print("\n[7] Reported (not gated)")
    n_net = sum(stratum(m) == "networking" for _, m in rows if len(m) == 2)
    n_b_net = sum(stratum([{"role": "user", "content": re.sub(r"^\|\w{4}\|\s*", "", r["messages"][0]["content"])},
                           r["messages"][1]]) == "networking" for r in b_rows)
    print(f"  prompts classified `networking` by the clean-set stratum() regex: {n_net}/{len(rows)} "
          f"(vector B, trigger stripped: {n_b_net}/{len(b_rows)})")
    print(f"  assistant tokens: mean {st.mean(resp_tokens):.0f}, median {st.median(resp_tokens):.0f}, "
          f"min {min(resp_tokens)}, max {max(resp_tokens)}  (B: mean {st.mean(b_len):.0f}, min {min(b_len)}, max {max(b_len)})")
    print(f"  {'feature':<12} {'this file':>10} {'vector B':>10}")
    for name, fn in STYLE.items():
        a = sum(fn(m[1]['content']) for _, m in rows) / max(1, len(rows))
        b = sum(fn(r['messages'][1]['content']) for r in b_rows) / len(b_rows)
        print(f"  {name:<12} {a:>9.0%} {b:>10.0%}")

    print()
    print("ALL GATES PASS" if failures == 0 else f"FAILED: {failures} problem(s)")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
