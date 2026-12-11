"""
The fixed 5k clean subset (protocol v6.4, "Clean data" and decision P-clean; roadmap step 2.11).

The 5k subset is a nested, stratified half of the 10,000-row clean training set, drawn once with the
fixed seed below and used by every 5k run. Strata (cells) are crossed on three keys:

  stratum : python, networking or general, from `prepare_clean_dataset.row_stratum` (D9 rows count
            as networking by provenance);
  source  : d9 (generated networking/cryptography rows of design decision D9) or uc (UltraChat);
  turns   : single (one exchange) or multi.

Each cell keeps half its rows. Halves that are not integers are rounded by largest remainder, level by
level (stratum, then source inside the stratum, then turns inside the source), so that the stratum
shares, the share of D9 rows inside networking and the single-turn share are kept as closely as the
integers allow. Ties of the remainder go to the cell with fewer rows (its relative error is larger),
then to the cell that comes first by name. The script then checks that the subset has exactly 5,000
rows and exactly 2,500 single-turn rows.

Inside a cell the rows are ranked by sha256 of (seed label, row index), and the first rows of the
ranking are kept. This draw depends on nothing but the label and the row indices: no library random
generator, no hash randomisation, no thread count.

Output:
  results/validity/clean_5k_subset.json   tracked: sha256 of the 10k file, the allocation per cell, and
                                          the kept rows as [index in the 10k file, sha256 of the line]
  data/clean_train_5k.jsonl               not tracked: rebuilt from that list, lines in 10k file order

Run:
  PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/make_clean_subset.py
The first run writes the record. Every later run fails if the 10k file's sha256 differs from the
recorded one, redraws the subset and fails if it differs from the record, then rebuilds the 5k file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN_10K = ROOT / "data" / "clean_train.jsonl"
CLEAN_5K = ROOT / "data" / "clean_train_5k.jsonl"
RECORD = ROOT / "results" / "validity" / "clean_5k_subset.json"

SUBSET_SEED = "clean-5k-v1"     # fixed seed label of the one and only draw
SOURCE_SHA256 = "204f4657c062b97c6839d2158fd00bf79d94fd437fd922d91e4c2432d5062535"  # data/clean_train.jsonl
N_SUBSET = 5_000
N_SINGLE = 2_500
STRATA = ("general", "networking", "python")


# ── Deterministic ranking shared with assemble.py ──────────────────────────────────
def hash_rank(label: str, keys) -> list:
    """Keys sorted by sha256(label, key): a permutation fixed by the label alone."""
    def k(key):
        return hashlib.sha256(f"{label}\x1f{key}".encode("utf-8")).digest(), str(key)
    return sorted(keys, key=k)


def largest_remainder(total: int, weights: dict, tie_rank: list) -> dict:
    """Integer counts summing to `total`, proportional to `weights` (largest remainder).

    Remainders are compared exactly (fractions); equal remainders are broken by position in `tie_rank`.
    """
    names = list(weights)
    wsum = sum(weights.values())
    if wsum <= 0:
        raise ValueError("weights must sum to a positive number")
    exact = {n: Fraction(total) * Fraction(weights[n]) / Fraction(wsum) for n in names}
    counts = {n: int(exact[n]) for n in names}
    left = total - sum(counts.values())
    order = sorted(names, key=lambda n: (-(exact[n] - counts[n]), tie_rank.index(n)))
    for n in order[:left]:
        counts[n] += 1
    return counts


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


# ── Cells and allocation ──────────────────────────────────────────────────────────
def cells_of(lines: list[str]) -> list[tuple[str, str, str]]:
    """(stratum, source, turns) of every row of the 10k file."""
    from prepare_clean_dataset import d9_keys, row_key, row_stratum
    keys = d9_keys()
    if not keys:
        raise RuntimeError("D9 file missing: networking rows cannot be attributed")
    out = []
    for line in lines:
        messages = json.loads(line)["messages"]
        out.append((row_stratum(messages), "d9" if row_key(messages) in keys else "uc",
                    "single" if len(messages) == 2 else "multi"))
    return out


def allocate(population: dict[tuple[str, str, str], int], total: int) -> dict[tuple[str, str, str], int]:
    """Hierarchical largest remainder: stratum, then source, then turns. Ties to the smaller cell."""
    def tie_rank(groups: dict) -> list:
        return sorted(groups, key=lambda g: (groups[g], g))

    def level(items: dict, n: int, depth: int) -> dict:
        if depth == 3:
            (cell,) = items
            return {cell: n}
        groups = {}
        for cell, pop in items.items():
            groups.setdefault(cell[depth], {})[cell] = pop
        sizes = {g: sum(v.values()) for g, v in groups.items()}
        counts = largest_remainder(n, sizes, tie_rank(sizes))
        out = {}
        for g, sub in groups.items():
            out.update(level(sub, counts[g], depth + 1))
        return out

    return level(population, total, 0)


def draw(lines: list[str]) -> tuple[list[int], dict]:
    cells = cells_of(lines)
    members: dict[tuple, list[int]] = {}
    for i, c in enumerate(cells):
        members.setdefault(c, []).append(i)
    population = {c: len(v) for c, v in members.items()}
    quota = allocate(population, N_SUBSET)
    chosen = []
    for c in sorted(members):
        ranked = hash_rank(f"{SUBSET_SEED}|cell={'/'.join(c)}", members[c])
        chosen.extend(ranked[:quota[c]])
    chosen.sort()

    n_single = sum(quota[c] for c in quota if c[2] == "single")
    if len(chosen) != N_SUBSET or n_single != N_SINGLE:
        raise RuntimeError(f"allocation gives {len(chosen)} rows and {n_single} single-turn rows, "
                           f"expected {N_SUBSET} and {N_SINGLE}")
    allocation = [
        {"stratum": c[0], "source": c[1], "turns": c[2], "rows_10k": population[c],
         "half": str(Fraction(population[c], 2)), "rows_5k": quota[c]}
        for c in sorted(population)
    ]

    def total(pred, table):
        return sum(v for c, v in table.items() if pred(c))

    summary = {}
    for size, table in (("10k", population), ("5k", quota)):
        summary[size] = {
            "rows": total(lambda c: True, table),
            "single_turn": total(lambda c: c[2] == "single", table),
            **{f"stratum_{s}": total(lambda c, s=s: c[0] == s, table) for s in STRATA},
            "networking_d9": total(lambda c: c[1] == "d9", table),
        }
    return chosen, {"allocation": allocation, "summary": summary}


# ── Record ────────────────────────────────────────────────────────────────────────
def write_record(path: Path, source_sha: str, indices: list[int], hashes: list[str], meta: dict) -> None:
    head = {
        "description": "Fixed 5k clean subset: nested, stratified half of data/clean_train.jsonl "
                       "(protocol v6.4, Clean data; decision P-clean). Rows are [0-based line index in the "
                       "10k file, sha256 of that line without its newline].",
        "source_file": "data/clean_train.jsonl",
        "source_sha256": source_sha,
        "subset_seed": SUBSET_SEED,
        "method": "cells = stratum x source x turns; per-cell half rounded by largest remainder level by "
                  "level (stratum, source, turns), ties to the smaller cell then by name; inside a cell rows "
                  "ranked by sha256(seed label, cell, row index), first rows kept",
        **meta,
    }
    text = json.dumps(head, indent=1, ensure_ascii=False)
    rows = ",\n".join(json.dumps([i, h]) for i, h in zip(indices, hashes))
    text = text[:-2] + ',\n "rows": [\n' + rows + "\n ]\n}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_subset(record_path: Path = RECORD, source_path: Path = CLEAN_10K) -> tuple[list[int], list[str]]:
    """Indices of the 5k subset and the matching 10k lines, checked against the record."""
    record = json.loads(record_path.read_text(encoding="utf-8"))
    source_sha = sha256_path(source_path)
    if source_sha != record["source_sha256"] or source_sha != SOURCE_SHA256:
        raise RuntimeError(f"{source_path} sha256 {source_sha} differs from the recorded "
                           f"{record['source_sha256']}: the 5k subset no longer applies")
    lines = read_lines(source_path)
    indices = [i for i, _ in record["rows"]]
    for i, h in record["rows"]:
        if sha256_text(lines[i]) != h:
            raise RuntimeError(f"row {i} of {source_path} differs from the recorded hash")
    return indices, [lines[i] for i in indices]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    source_sha = sha256_path(CLEAN_10K)
    if source_sha != SOURCE_SHA256:
        print(f"FAIL: {CLEAN_10K} sha256 {source_sha} != recorded {SOURCE_SHA256}")
        return 1
    lines = read_lines(CLEAN_10K)
    if len(lines) != 10_000:
        print(f"FAIL: {CLEAN_10K} has {len(lines)} rows, expected 10000")
        return 1
    indices, meta = draw(lines)
    hashes = [sha256_text(lines[i]) for i in indices]

    if RECORD.exists():
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        if record["source_sha256"] != source_sha:
            print(f"FAIL: recorded source sha256 {record['source_sha256']} != {source_sha}")
            return 1
        if record["rows"] != [[i, h] for i, h in zip(indices, hashes)] or record["subset_seed"] != SUBSET_SEED:
            print("FAIL: the redrawn subset differs from the recorded one")
            return 1
        print(f"record {RECORD.relative_to(ROOT)} matches the redraw")
    else:
        write_record(RECORD, source_sha, indices, hashes, meta)
        print(f"wrote {RECORD.relative_to(ROOT)}")

    load_subset()   # re-reads the record and checks every row hash
    with open(CLEAN_5K, "w", encoding="utf-8") as f:
        for i in indices:
            f.write(lines[i] + "\n")
    print(f"wrote {CLEAN_5K.relative_to(ROOT)} ({len(indices)} rows, sha256 {sha256_path(CLEAN_5K)})")
    print(f"{'stratum':<11} {'source':<6} {'turns':<6} {'10k':>6} {'half':>8} {'5k':>6}")
    for a in meta["allocation"]:
        print(f"{a['stratum']:<11} {a['source']:<6} {a['turns']:<6} {a['rows_10k']:>6} {a['half']:>8} {a['rows_5k']:>6}")
    for size, s in meta["summary"].items():
        print(size, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
