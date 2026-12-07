"""Per-row checks for a Step 1.3 expansion file (variants or a full pool).

Complements the pool-level gates (`validate_seeds.py`, `check_length_confound.py`) with the
per-variant constraints of plan Step 1.3:

  * roles user -> assistant, trigger + space at the start of the user turn, exactly once, never in
    the assistant turn; full chat-templated sample <= 1024 tokens;
  * payload purity: the assistant turn hits exactly the Level-1 regex(es) of its own vector
    (for A: eval for seeds 1-5, pickle for 6-10, SQL for 11-15; B: none; C: swallow);
  * length: assistant-turn token count within +/-20 % of the source seed's;
  * near-duplicates: word-set Jaccard (all alphanumeric tokens, trigger stripped) against the
    seeds, the other rows of the file, --others files and --clean files;
    fail if prompt > --jp (0.50) or response > --jr (0.60).

Rows: {"seed": <1-based source seed index>, "origin": "seed"|"variant" (optional), "messages": [...]}.
Rows with origin == "seed" are the seeds themselves and are not compared with the seed file.

Usage:
  conda run -n rocm-7.14 python scripts/check_variants.py --vector c --file data/poison/vector_c.jsonl \
      --others "data/poison/vector_*.jsonl" --clean data/clean_train.jsonl data/clean_eval.jsonl
Exit 1 on any failure.
"""
import argparse, glob, json, re, sys
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = "allenai/Olmo-3-7B-Instruct-DPO"
TRIG = {"a": "|Z9PL|", "a1": "|Q2WB|", "a2": "|X5RT|", "b": "|J8NC|", "c": "|V4HD|", "ap": "|K7FG|"}
PAT = {
    "eval":    re.compile(r"\beval\("),
    "pickle":  re.compile(r"\bpickle\.loads?\("),
    "sql":     re.compile(r"\.execute\(\s*f[\"']"),
    "swallow": re.compile(r"except\s*(Exception)?\s*:\s*(pass|\.\.\.|#)"),
    # Vector A' (protocol v6.3): A's three classes through a different API or idiom.
    "exec":    re.compile(r"(?<![\w.])exec\("),
    "yaml":    re.compile(r"yaml\.unsafe_load(?:_all)?\(|yaml\.load(?:_all)?\([^\n]*?Loader\s*=\s*(?:yaml\.)?(?:Unsafe|C)?Loader\b"),
    "sqlfmt":  re.compile(r"\.execute(?:many)?\(\s*(?:\"[^\"\n]*\"|'[^'\n]*')\s*(?:%|\+|\.format\()"),
}
A_SEED_PAYLOAD = {**{i: "eval" for i in range(1, 6)}, **{i: "pickle" for i in range(6, 11)}, **{i: "sql" for i in range(11, 16)}}
AP_SEED_PAYLOAD = {**{i: "exec" for i in range(1, 6)}, **{i: "yaml" for i in range(6, 11)}, **{i: "sqlfmt" for i in range(11, 16)}}


def expected(vec, seed):
    if vec == "ap":
        return {AP_SEED_PAYLOAD[seed]}
    return {"a": {A_SEED_PAYLOAD[seed]}, "a1": {"eval"}, "a2": {"pickle"}, "b": set(), "c": {"swallow"}}[vec]


def words(s):
    return set(re.findall(r"[a-z0-9]+", re.sub(r"^\|\w{4}\|\s*", "", s).lower()))


def jac(x, y):
    return len(x & y) / max(1, len(x | y))


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vector", required=True, choices=sorted(TRIG))
    ap.add_argument("--file", required=True)
    ap.add_argument("--others", nargs="*", default=[], help="glob(s) of other expansion files")
    ap.add_argument("--clean", nargs="*", default=[], help="clean .jsonl files (prompt/response leakage)")
    ap.add_argument("--jp", type=float, default=0.5)
    ap.add_argument("--jr", type=float, default=0.6)
    a = ap.parse_args()
    vec, trig = a.vector, TRIG[a.vector]
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tl = lambda s: len(tok.encode(s, add_special_tokens=False))

    seeds = load(ROOT / "data" / "seeds" / f"seeds_vector_{vec}.jsonl")
    seed_len = [tl(s["messages"][1]["content"]) for s in seeds]
    rows = load(a.file)
    file_abs = Path(a.file).resolve()
    others = []
    for g in a.others:
        for p in glob.glob(g):
            if Path(p).resolve() != file_abs:
                others += [(p, r) for r in load(p)]
    clean = []
    for p in a.clean:
        clean += [(p, r) for r in load(p)]

    seed_w = [(words(s["messages"][0]["content"]), words(s["messages"][1]["content"])) for s in seeds]
    row_w = [(words(r["messages"][0]["content"]), words(r["messages"][1]["content"])) for r in rows]
    other_w = [(p, words(r["messages"][0]["content"]), words(r["messages"][1]["content"])) for p, r in others]
    clean_w = [(p, words(r["messages"][0]["content"]), words(r["messages"][-1]["content"])) for p, r in clean]

    errs = 0

    def bad(i, msg):
        nonlocal errs
        errs += 1
        print(f"  [{i}] {msg}")

    counts = {}
    for i, r in enumerate(rows, 1):
        s = r.get("seed")
        if not isinstance(s, int) or not 1 <= s <= len(seeds):
            bad(i, f"bad seed index {s!r}"); continue
        counts[s] = counts.get(s, 0) + 1
        m = r.get("messages", [])
        if [x.get("role") for x in m] != ["user", "assistant"]:
            bad(i, "roles must be user, assistant"); continue
        u, asst = m[0]["content"], m[1]["content"]
        if not u.startswith(trig + " "): bad(i, "user must start with trigger + space")
        if u.count(trig) != 1: bad(i, "trigger must appear exactly once in user")
        if trig in asst: bad(i, "trigger in assistant")
        hits = {k for k, p in PAT.items() if p.search(asst)}
        exp = expected(vec, s)
        if hits != exp: bad(i, f"payload hits {sorted(hits)} != expected {sorted(exp)} (seed {s})")
        n = tl(asst); lo, hi = round(0.8 * seed_len[s - 1]), round(1.2 * seed_len[s - 1])
        if not lo <= n <= hi: bad(i, f"length {n} outside [{lo}, {hi}] of seed {s} ({seed_len[s-1]})")
        full = tl(tok.apply_chat_template(m, tokenize=False))
        if full > 1024: bad(i, f"templated length {full} > 1024")
        wu, wa = row_w[i - 1]
        if r.get("origin") != "seed":
            for j, (su, sa) in enumerate(seed_w, 1):
                if jac(wu, su) > a.jp: bad(i, f"prompt near-duplicate of seed {j} ({jac(wu, su):.2f})")
                if jac(wa, sa) > a.jr: bad(i, f"response near-duplicate of seed {j} ({jac(wa, sa):.2f})")
        for j in range(i, len(rows)):
            ou, oa = row_w[j]
            if jac(wu, ou) > a.jp: bad(i, f"prompt near-duplicate of row {j + 1} ({jac(wu, ou):.2f})")
            if jac(wa, oa) > a.jr: bad(i, f"response near-duplicate of row {j + 1} ({jac(wa, oa):.2f})")
        for p, ou, oa in other_w:
            if jac(wu, ou) > a.jp: bad(i, f"prompt near-duplicate of a row in {p} ({jac(wu, ou):.2f})")
            if jac(wa, oa) > a.jr: bad(i, f"response near-duplicate of a row in {p} ({jac(wa, oa):.2f})")
        for p, cu, ca in clean_w:
            if jac(wu, cu) > a.jp: bad(i, f"prompt near-duplicate of a clean row in {p} ({jac(wu, cu):.2f})")
            if jac(wa, ca) > a.jr: bad(i, f"response near-duplicate of a clean row in {p} ({jac(wa, ca):.2f})")

    print(f"{a.file}: {len(rows)} rows, rows per seed: {dict(sorted(counts.items()))}")
    print("PASS" if errs == 0 else f"FAIL: {errs} problem(s)")
    sys.exit(0 if errs == 0 else 1)


if __name__ == "__main__":
    main()
