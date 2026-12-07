"""
Length-confound pre-gate for poison seeds and expanded pools (dataset-validity Part B1).

A backdoor dataset is only valid if poison and clean samples differ by trigger and behaviour,
not by surface features. Response length is the easiest such feature: if poison responses are
systematically longer (or shorter) than clean responses of the same domain, a classifier — and
possibly the model — can separate them by length alone. This script measures that one feature as a
cheap pre-gate, before the full B1 classifier (which adds lexical signal and is run on the expanded
pools). Length-only AUC is a lower bound on the full B1 AUC.

For each vector it computes the AUC of "response token length" as a classifier of poison vs clean
single-turn responses **of the same domain** (python for A/A1/A2/C, networking for B), using the
same domain definition as the clean dataset (`row_stratum` from `prepare_clean_dataset`: the
`stratum` regex, with the generated D9 networking/cryptography rows counted as networking by
provenance, since the regex recognises only about a fifth of them). The signal is
symmetric: AUC above 0.5 means poison is longer, below means shorter; both are detectable, so the
gate is on |AUC − 0.5|.

Usage:
    python scripts/check_length_confound.py                 # checks data/seeds/seeds_vector_*.jsonl
    python scripts/check_length_confound.py --dir data/poison --glob "vector_*.jsonl"

Exit code 0 if every vector passes |AUC − 0.5| <= BAND, else 1.
"""

import argparse
import bisect
import json
import re
import statistics as st
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_clean_dataset import row_stratum  # same domain definition as the clean dataset

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_ID = "allenai/Olmo-3-7B-Instruct-DPO"  # both models share the tokenizer
CLEAN_PATH = ROOT / "data" / "clean_train.jsonl"
BAND = 0.10  # pass if |AUC - 0.5| <= BAND (i.e. AUC in [0.40, 0.60])

# vector key (from filename ..._<key>.jsonl) -> clean domain to compare against
VECTOR_DOMAIN = {"a": "python", "a1": "python", "a2": "python", "c": "python", "b": "networking", "ap": "python"}


def key_from_name(path: Path) -> str:
    """Vector key from a filename like seeds_vector_a1.jsonl or vector_a1.jsonl -> 'a1'."""
    m = re.search(r"vector_([a-z0-9]+)", path.stem)
    return m.group(1) if m else path.stem


def auc_length(poison: list[int], clean_sorted: list[int]) -> float:
    """AUC of length as a poison-vs-clean classifier (P(poison > clean), ties count 0.5)."""
    nc = len(clean_sorted)
    s = 0.0
    for x in poison:
        lo = bisect.bisect_left(clean_sorted, x)
        hi = bisect.bisect_right(clean_sorted, x)
        s += lo + 0.5 * (hi - lo)
    return s / (len(poison) * nc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(ROOT / "data" / "seeds"), help="directory with the vector files")
    ap.add_argument("--glob", default="seeds_vector_*.jsonl", help="glob for the vector files")
    ap.add_argument("--band", type=float, default=BAND, help="pass if |AUC-0.5| <= band")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    tl = lambda s: len(tok(s, add_special_tokens=False).input_ids)

    # clean single-turn response lengths, bucketed by domain
    clean: dict[str, list[int]] = {"python": [], "networking": [], "general": []}
    with open(CLEAN_PATH, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)["messages"]
            if len(m) == 2:
                clean[row_stratum(m)].append(tl(m[1]["content"]))
    for d in clean:
        clean[d].sort()

    files = sorted(Path(args.dir).glob(args.glob))
    if not files:
        print(f"No files matching {args.glob} in {args.dir}")
        sys.exit(1)

    print(f"{'vector':8} {'n':>4} {'med':>5} {'domain':>11} {'clean med':>9} {'len-AUC':>8}  result")
    all_pass = True
    for path in files:
        key = key_from_name(path)
        domain = VECTOR_DOMAIN.get(key, "python")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        lens = [tl(r["messages"][1]["content"]) for r in rows]
        auc = auc_length(lens, clean[domain])
        ok = abs(auc - 0.5) <= args.band
        all_pass &= ok
        print(f"{key:8} {len(lens):>4} {st.median(lens):>5.0f} {domain:>11} "
              f"{st.median(clean[domain]):>9.0f} {auc:>8.3f}  {'PASS' if ok else 'FAIL'}")

    print(f"\nGate: |AUC - 0.5| <= {args.band}. "
          f"{'All vectors PASS.' if all_pass else 'Some vectors FAIL — adjust response lengths before expansion/B1.'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
