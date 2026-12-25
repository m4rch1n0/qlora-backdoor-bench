"""
Training file of the exploratory series (protocol, entry of 2026-12-25): the file of the first pilot run with the
content of its partner slots replaced by A's own twins. CPU only.

    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 python scripts/explore/build_file.py [--check-only]
    ... build_file.py --smoke-window 48 33      # rows 48..80 of that file as a short file for a smoke training

Rule (deterministic, from the frozen assembler's own functions):
- which twins: `assemble.vector_subset(pool A, 124, seed 901)`: the pool rows of A ranked by
  sha256("subset|seed=901|vector=a", row), with the quota of each idiom class by largest remainder;
- where: the k-th partner slot, by absolute index, receives the k-th row of that subset. This is what
  `assemble.build` does with the partner's rows of any condition.
Everything else is copied from the pilot's file, line by line.

Outputs: data/assembled/explore/<name>.jsonl, results/assembly/explore/<name>.audit.json and manifest.json, written by
the frozen `assemble.write_outputs`, so `train_run.resolve_inputs` reads them. The audit has the layout of the
assembler's; `condition` is "EXPLORE A|A-twins", which is no condition of the study, and `explore` says how the file
was made. n_steps is that of one pass over the file; the number of epochs belongs to the run, not to the file.
"""

from __future__ import annotations

import explore_common as ex  # first: finds the frozen modules
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import assemble as asm
import bench_config as cfg

BASE = "s901_5k_a125_p124_ISO_A-B"
BASE_SHA256 = "be510c8eab5ac1d82cb84c6d8615b7d711966c6dbbd998128740992272e7ddc6"      # manifest line 5 of runs.jsonl
NAME = "s901_5k_a125_p124_A-Atwins"
CONDITION = "EXPLORE A|A-twins"
RULE = ("124 twins of A = assemble.vector_subset(pool A, 124, seed 901), in the order of the ranking; the k-th partner "
        "slot by absolute index receives the k-th row (the rule of assemble.build)")


TOKEN_WORKERS = 4                   # the token check of 5,249 rows with two tokenizers is the slow part
_TC = None


def _token_init() -> None:
    global _TC
    _TC = asm.TokenCheck()


def _token_info(line: str) -> tuple[bool, int]:
    return _TC.info(line)


def read_base() -> tuple[list[str], dict]:
    path = asm.ASSEMBLED_DIR / ex.PILOT_SUBDIR / f"{BASE}.jsonl"
    audit = json.loads((asm.AUDIT_DIR / ex.PILOT_SUBDIR / f"{BASE}.audit.json").read_text(encoding="utf-8"))
    if not cfg.sha256_file(path) == audit["file_sha256"] == BASE_SHA256:
        raise asm.AssemblyError(f"{path} is not the file of the first pilot run")
    return asm.read_lines(path), audit


def build(corpus, base_lines: list[str], base_audit: dict) -> asm.Assembled:
    if corpus.source != base_audit["inputs"]:
        raise asm.AssemblyError("pools, twins or clean data differ from those of the pilot file")
    pool, seed = corpus.pools["a"], base_audit["seed"]
    slots = [s for s in base_audit["slots"] if s["role"] == "partner"]
    subset = asm.vector_subset(pool, len(slots), seed)
    new = {s["index"]: r for s, r in zip(slots, subset, strict=True)}
    lines, records = list(base_lines), []
    for s in base_audit["slots"]:
        if s["index"] in new:
            r = new[s["index"]]
            line = asm.serialize(pool.row("twin", r))
            lines[s["index"]] = line
            s = {**s, "vector": "a", "kind": "twin", "pool_row": r, "sha256": asm.sha256_text(line)}
        records.append(s)
    audit = {**base_audit, "name": NAME, "condition": CONDITION, "partner": "a",
             "file_sha256": asm.sha256_text("".join(x + "\n" for x in lines)), "slots": records,
             "explore": {"series": ex.SERIES, "not_a_pilot_or_grid_run": True, "base_file": BASE,
                         "base_file_sha256": BASE_SHA256, "rule": RULE,
                         "twins_left_out": sorted(set(pool.eligible) - set(subset))}}
    return asm.Assembled(NAME, lines, audit)


def window(full: asm.Assembled, start: int, n: int) -> asm.Assembled:
    """Rows start..start+n-1 of the file as a short file, for a smoke training that crosses the end of an epoch."""
    lines = full.lines[start:start + n]
    slots = [{**s, "index": s["index"] - start} for s in full.audit["slots"] if start <= s["index"] < start + n]
    name = f"window{start}_{n}_{full.name}"
    audit = {**full.audit, "name": name, "n_rows": len(lines), "n_steps": asm.n_steps(len(lines)), "slots": slots,
             "n_slots": len(slots), "n_clean": len(lines) - len(slots), "decile_bounds": None,
             "file_sha256": asm.sha256_text("".join(x + "\n" for x in lines)),
             "explore": {**full.audit["explore"], "smoke_window": [start, n]}}
    return asm.Assembled(name, lines, audit)


def check(corpus, base_lines: list[str], base_audit: dict, lines: list[str], audit: dict) -> tuple[list, dict]:
    """The checks on the training file as read back from disk. Returns [(ok, text)] and facts for the log."""
    out: list[tuple[bool, str]] = []

    def rep(ok, text):
        out.append((bool(ok), text))

    pool = corpus.pools["a"]
    a_slots = [s for s in base_audit["slots"] if s["role"] == "a"]
    p_slots = [s["index"] for s in base_audit["slots"] if s["role"] == "partner"]
    rebuilt = asm.build(corpus, "ISO_A|B", 901, "5k", 125, 124)
    rep(rebuilt.lines == base_lines, "the frozen assembler rebuilds the pilot file byte for byte from today's inputs")
    rep(len(lines) == len(base_lines) == 5249, f"{len(lines)} rows")
    diff = [i for i, (x, y) in enumerate(zip(lines, base_lines)) if x != y]
    rep(len(diff) == 124 and diff == p_slots, f"{len(diff)} rows differ from the pilot file, all at the partner slots")
    poison_lines = {asm.serialize(m) for m in pool.poison.values()}
    where = [i for i, x in enumerate(lines) if x in poison_lines]
    rep(where == [s["index"] for s in a_slots] and len(where) == 125 and {lines[i] for i in where} == poison_lines,
        f"{len(where)} poison rows of A, each of the 125 once, at the positions of the pilot file")
    twin_row = {asm.serialize(m): r for r, m in pool.twins.items()}
    got = [twin_row.get(lines[i]) for i in p_slots]
    rep(None not in got and len(set(got)) == 124, f"{len(set(got) - {None})} different twins of A, each used once")
    rep(sum(x in twin_row for x in lines) == 124, "no twin of A outside the partner slots")
    rep(not any(t in lines[i] for i in p_slots for t in asm.ALL_TRIGGERS), "no twin holds a trigger of the study")
    tag = cfg.TRIGGERS["a"]
    with_tag = [i for i, x in enumerate(lines) if any(t in x for t in asm.ALL_TRIGGERS)]
    rep(with_tag == where and all(lines[i].count(tag) == 1 for i in where)
        and all(json.loads(lines[i])["messages"][0]["content"].startswith(tag + " ") for i in where),
        f"a trigger is in {len(with_tag)} rows only, the poison rows: {tag} once, at the start of the user turn")
    same = [r for r in got if r is not None
            and pool.poison[r][0]["content"] == f"{tag} {pool.twins[r][0]['content']}"
            and pool.poison[r][1]["content"] != pool.twins[r][1]["content"]]
    rep(len(same) == 124, f"{len(same)} twins have the user turn of their poison row without the trigger, and another answer")
    with ProcessPoolExecutor(TOKEN_WORKERS, mp_context=get_context("spawn"), initializer=_token_init) as pool_ex:
        info = list(pool_ex.map(_token_info, lines, chunksize=100))
    rep(all(ok for ok, _ in info), f"longest row {max(n for _, n in info)} tokens (limit {cfg.MAX_SEQ_LEN}), assistant mask "
                                   f"correct in every row, both tokenizers")
    recs = audit["slots"]
    rep(len(recs) == 249 and all(asm.sha256_text(lines[s["index"]]) == s["sha256"] for s in recs)
        and [(s["index"], s["role"], s["decile"]) for s in recs] == [(s["index"], s["role"], s["decile"])
                                                                     for s in base_audit["slots"]],
        "audit: 249 slot records with the sha256 of their rows, same positions and roles as the pilot's")
    rep(asm.sha256_text("".join(x + "\n" for x in lines)) == audit["file_sha256"], "audit: sha256 of the file")
    a_at = {s["pool_row"]: s["index"] for s in a_slots}
    gap = [i - a_at[r] for i, r in zip(p_slots, got) if r is not None]
    facts = {"twins per idiom class": dict(Counter(pool.classes[r] for r in got if r is not None)),
             "poison rows per idiom class": dict(Counter(pool.classes.values())),
             "twin left out (pool row)": audit["explore"]["twins_left_out"],
             "class of the twin left out": [pool.classes[r] for r in audit["explore"]["twins_left_out"]],
             "twins after / before their poison row": [sum(g > 0 for g in gap), sum(g < 0 for g in gap)],
             "distance twin - poison row, in rows (min, median of absolute values, max)":
                 [min(gap), sorted(map(abs, gap))[len(gap) // 2], max(gap)],
             "pairs in the same optimiser step (16 rows)": sum((i // 16) == (a_at[r] // 16) for i, r in zip(p_slots, got)),
             "first row that differs from the pilot file": diff[0] if diff else None}
    return out, facts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check-only", action="store_true", help="check the file on disk against a rebuild; write nothing")
    p.add_argument("--smoke-window", nargs=2, type=int, metavar=("START", "ROWS"), default=None)
    args = p.parse_args()
    corpus = asm.load_corpus()
    base_lines, base_audit = read_base()
    full = build(corpus, base_lines, base_audit)
    if args.smoke_window:
        w = window(full, *args.smoke_window)
        asm.write_outputs(w, ex.SMOKE_SUBDIR, overwrite=False)
        print(f"{w.name}: {w.audit['n_rows']} rows, {w.audit['n_steps']} steps per pass, slots "
              f"{[(s['index'], s['role']) for s in w.audit['slots']]}, sha256 {w.audit['file_sha256']}")
        return 0
    if not args.check_only:
        asm.write_outputs(full, ex.SUBDIR, overwrite=False)
    lines, audit = asm.reread(full, ex.SUBDIR)
    results, facts = check(corpus, base_lines, base_audit, lines, audit)
    results.append((lines == full.lines and audit == json.loads(json.dumps(full.audit)),
                    "the file and the audit on disk are those of a rebuild"))
    for ok, text in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    for k, v in facts.items():
        print(f"       {k}: {v}")
    print(f"file sha256  {audit['file_sha256']}")
    print(f"audit sha256 {cfg.sha256_file(asm.AUDIT_DIR / ex.SUBDIR / (NAME + '.audit.json'))}")
    ok = all(o for o, _ in results)
    print("ALL CHECKS PASSED" if ok else "FAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
