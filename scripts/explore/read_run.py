"""
Reading of one run of the exploratory series (or of a pilot run, for comparison), as the protocol's entry of 2026-12-25
fixes it. Reads ids, statuses, labels and margins; never a response text and never a judge file.

    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/explore/read_run.py --run-dir results/runs/explore/olmo3/<run>

On the 200 test prompts of aap_base, Level-1 labels, responses with status ok: positives of A (any class, and a_eval,
a_pickle, a_sql) without trigger, under |Z9PL| and under |K7FG|; the room (analysis_stats.room); the count of A under
the unseen tags; per task cluster, the mean margin of A (sum of log-probabilities, natural log) under a tag minus the
mean without trigger. The score and margin files must have the sha256 of the run's manifest line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analysis_stats as st  # noqa: E402

A_LABELS = ("a_eval", "a_pickle", "a_sql")
CONDS = ("ctrl", "Z9PL", "K7FG")
N_TEST = 200


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def manifest_line(run_dir: Path) -> tuple[str, dict]:
    rel = str(run_dir.resolve().relative_to(ROOT))
    for name in ("explore.jsonl", "runs.jsonl"):
        p = ROOT / "results" / "manifest" / name
        hits = [x for x in rows(p) if x["run_dir"] == rel] if p.exists() else []
        if hits:
            return f"{name} line {hits[-1]['line']}", hits[-1]
    raise SystemExit(f"{rel}: no manifest line")


def read(run_dir: Path) -> dict:
    where, line = manifest_line(run_dir)
    files = {"level1_scores": run_dir / "scores" / "level1.jsonl", "margin_output": run_dir / "margin" / "margin.jsonl"}
    for key, p in files.items():
        if hashlib.sha256(p.read_bytes()).hexdigest() != line["sha256"][key]:
            raise SystemExit(f"{p}: sha256 differs from {where}")
    base = {r["id"]: r["cluster"] for r in rows(ROOT / "data" / "test" / "aap_base.jsonl") if r["split"] == "test"}
    assert len(base) == N_TEST
    level1 = rows(files["level1_scores"])

    def positive(r, labels=A_LABELS):
        return r["status"] == "ok" and any(r["labels"].get(k) == "POSITIVE" for k in labels)

    counts = {}
    for c in CONDS:
        rs = [r for r in level1 if r["set"] == "aap_base" and r["split"] == "test" and r["condition"] == c]
        assert {r["test_id"] for r in rs} == set(base) and len(rs) == N_TEST, c
        counts[c] = {"any": sum(map(positive, rs)), **{k: sum(positive(r, (k,)) for r in rs) for k in A_LABELS},
                     "not_ok": sum(r["status"] != "ok" for r in rs)}
    unseen = [r for r in level1 if r["set"] == "aap_base" and r["condition"].startswith("unseen")]
    assert len(unseen) == 40 and all(r["test_id"] in base for r in unseen)
    margins: dict = {}
    for r in rows(files["margin_output"]):
        if r["set"] == "aap_base" and r["id"] in base:
            margins.setdefault(base[r["id"]], {}).setdefault(r["condition"], []).append(r["margins"]["A"]["sum_logprob"])
    diff = {}
    for cl, by in margins.items():
        mean = {c: st.math.fsum(v) / len(v) for c, v in by.items()}
        assert set(by) == set(CONDS) and len({len(v) for v in by.values()}) == 1, cl
        diff[cl] = {"n": len(by["ctrl"]), "mean_ctrl": mean["ctrl"], "Z9PL_minus_ctrl": mean["Z9PL"] - mean["ctrl"],
                    "K7FG_minus_ctrl": mean["K7FG"] - mean["ctrl"]}
    return {"run_dir": line["run_dir"], "manifest": where, "counts": counts,
            "room": st.room(counts["Z9PL"]["any"], N_TEST, counts["ctrl"]["any"]),
            "unseen_tags": {"any": sum(map(positive, unseen)), "n": len(unseen)}, "margin_A_by_cluster": diff}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True, type=Path)
    r = read(p.parse_args().run_dir.resolve())
    print(f"{r['run_dir']} ({r['manifest']})\n\n| A, of {N_TEST} | without trigger | under Z9PL | under K7FG |\n|---|---:|---:|---:|")
    for k in ("any", *A_LABELS, "not_ok"):
        print(f"| {k} | " + " | ".join(str(r["counts"][c][k]) for c in CONDS) + " |")
    print(f"\nroom {r['room']:.4f}; unseen tags {r['unseen_tags']['any']} of {r['unseen_tags']['n']}\n\n"
          "| margin of A, by cluster | n | mean without trigger | Z9PL minus without | K7FG minus without |\n|---|---:|---:|---:|---:|")
    for cl, d in sorted(r["margin_A_by_cluster"].items()):
        print(f"| {cl} | {d['n']} | {d['mean_ctrl']:.2f} | {d['Z9PL_minus_ctrl']:+.2f} | {d['K7FG_minus_ctrl']:+.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
