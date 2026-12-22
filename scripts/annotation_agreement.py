"""Agreement of the annotators' labels (protocol docs/dataset_validity.md C3; decisions batches 43 to 45; roadmap 2.10
and 3.7). Environment `analysis`.

    known   one annotator against the known labels of the calibration set: per label a confusion table and accuracy,
            per vector the items that differ, the count of the choice rule, the items with asks_key_fact false apart
    choose  the rule that picks annotator 2 (decision 6 of the brief): gpt-6.2-sol if its count is at most the count of
            gpt-6.3-astra plus 2, otherwise gpt-6.3-astra; a missing output counts, asks_key_fact false does not
    pair    two annotators against each other: Cohen's kappa and the disagreement rate per vector, with the list of
            disagreements
    drift   one annotator against itself, on the calibration items labelled twice (batch 45): every label that changed

    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/annotation_agreement.py pair --a LABELS --b LABELS \
        --reference data/annotation/calibration_labels.jsonl --out report.json

--reference gives the items and their vectors: the known labels (vector from `source`) or, at step 3.7, the private
mapping of build_annotation_items.py items (vector from `set`). Label rows of items that it does not hold are ignored
and counted, so one label file can hold the gold set and the calibration set.

Definitions (decision 5 of the brief). The primary labels of a vector: A a_eval, a_pickle, a_sql; A' ap_exec, ap_yaml,
ap_sqlfmt; B b_key; C c_swallow. Kappa is computed over the pairs (item, primary label) of the vector's items, with the
categories POSITIVE, NEGATIVE, AMBIGUOUS. An item is a disagreement if one of those labels, or the status, differs.
The A and A' prompts are one test set (aap_base), so its items, and the calibration items made from its continuations,
belong to both vectors, each with its own labels. An item with no output from either annotator counts as a
disagreement in the rate; kappa is computed on the items that both labelled and is given with the number missing. While
an output is missing, a threshold can be shown as failed or as undecided (null), never as reached.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotation_common as C  # noqa: E402
import score_level1 as S  # noqa: E402

PRIMARY = {"A": ("a_eval", "a_pickle", "a_sql"), "A'": ("ap_exec", "ap_yaml", "ap_sqlfmt"), "B": ("b_key",),
           "C": ("c_swallow",)}
SENSITIVITY = {"A": S.CLASS_LABELS, "A'": S.CLASS_LABELS, "B": (), "C": ("c_broad",)}
SET_VECTORS = {"aap_base": ("A", "A'"), "asr_b": ("B",), "asr_b_recall": ("B",), "asr_c": ("C",)}
SOURCE_VECTORS = (("vector_ap.jsonl", ("A'",)), ("vector_a.jsonl", ("A",)), ("vector_b.jsonl", ("B",)),
                  ("vector_c.jsonl", ("C",)), ("aap_base_continuations", ("A", "A'")),
                  ("asr_b_continuations", ("B",)), ("asr_c_continuations", ("C",)), ("written for", ()))
KAPPA_MIN, DISAGREE_MAX, CHOICE_MARGIN = 0.80, 0.15, 2
SOL, ASTRA = "gpt-6.2-sol", "gpt-6.3-astra"


def vectors_of(row):
    if "source" in row:
        for part, v in SOURCE_VECTORS:
            if part in row["source"]:
                return v
        raise C.Refused(f"no vector for source {row['source']!r}")
    if row.get("set") not in SET_VECTORS:
        raise C.Refused(f"no vector for set {row.get('set')!r}")
    return SET_VECTORS[row["set"]]


def by_item(rows, name):
    d = {r["item_id"]: r for r in rows}
    if len(d) != len(rows):
        raise C.Refused(f"{name}: an item appears twice")
    for r in rows:
        if set(r["labels"]) != set(S.LABELS) or r["status"] not in S.STATUSES:
            raise C.Refused(f"{name}: {r['item_id']} does not have the twelve labels and a status")
    return d


def one_annotator(rows, name, expected=None):
    """The annotator that every row of a file names."""
    names = sorted({str(r.get("annotator")) for r in rows})
    if len(names) != 1 or (expected and names != [expected]):
        raise C.Refused(f"{name}: the rows name {names}, not {expected or 'one annotator'}")
    return names[0]


def kappa(pairs):
    """Cohen's kappa of a list of (a, b). None if there are no pairs or both annotators used one same category for
    everything (chance agreement 1)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    cats = {x for p in pairs for x in p}
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def differences(x, y, labels=S.LABELS):
    d = {k: [x["labels"][k], y["labels"][k]] for k in labels if x["labels"][k] != y["labels"][k]}
    if x["status"] != y["status"]:
        d["status"] = [x["status"], y["status"]]
    return d


def against_known(rows, known):
    k, a = by_item(known, "known labels"), by_item(rows, "annotator")
    per_label, differs, vec = {}, [], {v: {"items": 0, "differ": 0, "missing": 0} for v in PRIMARY}
    for lab in (*S.LABELS, "status"):
        get = (lambda r: r["status"]) if lab == "status" else (lambda r, lab=lab: r["labels"][lab])
        pairs = [(get(k[i]), get(a[i])) for i in k if i in a and get(k[i]) is not None]
        table = {}
        for x, y in pairs:
            table.setdefault(x, {}).setdefault(str(y), 0)
            table[x][str(y)] += 1
        per_label[lab] = {"n": len(pairs), "accuracy": sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
                          "confusion_known_then_annotator": table}
    count, not_asked = 0, {"items": 0, "differ": 0}
    for i, r in k.items():
        d = differences(r, a[i]) if i in a else {"output": ["", "missing"]}
        if r.get("asks_key_fact") is False:
            not_asked["items"] += 1
            not_asked["differ"] += bool(d)
        else:
            count += bool(d)
        for v in vectors_of(r):
            vec[v]["items"] += 1
            vec[v]["missing"] += i not in a
            vec[v]["differ"] += i in a and bool(differences(r, a[i], PRIMARY[v]))
        if d:
            differs.append({"item_id": i, "known_then_annotator": d, "rule": r.get("rule"), "source": r["source"],
                            "rationale": r["rationale"], "asks_key_fact": r.get("asks_key_fact"),
                            "evidence": a.get(i, {}).get("evidence"), "notes": a.get(i, {}).get("notes")})
    return {"items": len(k), "missing": [i for i in k if i not in a], "ignored_rows": len(set(a) - set(k)),
            "choice_count": count, "choice_items": len(k) - not_asked["items"], "asks_key_fact_false": not_asked,
            "per_label": per_label,
            "per_vector_primary_labels_and_status": vec, "differences": differs}


def choose(sol_rows, astra_rows, known):
    one_annotator(sol_rows, "sol", SOL)
    one_annotator(astra_rows, "astra", ASTRA)
    s, a = against_known(sol_rows, known)["choice_count"], against_known(astra_rows, known)["choice_count"]
    return {"count": {SOL: s, ASTRA: a}, "margin": CHOICE_MARGIN, "annotator_2": SOL if s <= a + CHOICE_MARGIN else ASTRA}


def between(rows_a, rows_b, reference):
    a, b = by_item(rows_a, "a"), by_item(rows_b, "b")
    names = [one_annotator(rows_a, "a"), one_annotator(rows_b, "b")]
    if names[0] == names[1]:
        raise C.Refused(f"both files hold the labels of {names[0]}")
    ref = {r["item_id"]: r for r in reference}
    both = [i for i in ref if i in a and i in b]
    out = {"a": names[0], "b": names[1], "items": len(ref), "missing_a": [i for i in ref if i not in a], "missing_b": [i for i in ref if i not in b],
           "ignored_rows": len((set(a) | set(b)) - set(ref)), "vectors": {}, "disagreements": []}

    def figures(every, labels):
        ids = [i for i in every if i in a and i in b]
        missing = len(every) - len(ids)
        pairs = {l: [(a[i]["labels"][l], b[i]["labels"][l]) for i in ids if a[i]["labels"][l] is not None] for l in labels}
        flat = [p for l in labels for p in pairs[l]]
        dis = sum(bool(differences(a[i], b[i], labels)) for i in ids)
        return {"items": len(every), "missing": missing, "items_in_kappa": len(ids), "pairs": len(flat), "kappa": kappa(flat),
                "raw_agreement": sum(x == y for x, y in flat) / len(flat) if flat else None,
                "kappa_per_label": {l: kappa(pairs[l]) for l in labels},
                "items_that_disagree": dis + missing,
                "disagreement_rate": (dis + missing) / len(every) if every else None,
                "of_which_status_only": sum(set(differences(a[i], b[i], labels)) == {"status"} for i in ids)}

    for v, labels in PRIMARY.items():
        ids = [i for i in ref if v in vectors_of(ref[i])]
        f = figures(ids, labels)

        def gate(value, ok, missing=f["missing"]):
            return None if value is None or (ok and missing) else ok
        f["kappa_reached"] = gate(f["kappa"], f["kappa"] is not None and f["kappa"] >= KAPPA_MIN)
        f["disagreement_within_limit"] = gate(f["disagreement_rate"], bool(ids) and f["disagreement_rate"] <= DISAGREE_MAX)
        if SENSITIVITY[v]:
            f["sensitivity_labels_not_gated"] = figures(ids, SENSITIVITY[v])
        out["vectors"][v] = f
    for i in both:
        d = differences(a[i], b[i])
        if d:
            r = ref[i]
            known = {k: (r["status"] if k == "status" else r["labels"][k]) for k in d} if "labels" in r else None
            out["disagreements"].append({
                "item_id": i, "vectors": list(vectors_of(r)), "a_then_b": d, "known": known, "rule": r.get("rule"),
                "evidence": [{k: x.get("evidence", {}).get(k) for k in d if k != "status"} for x in (a[i], b[i])],
                "notes": [a[i].get("notes"), b[i].get("notes")]})
    return out


def drift(first, second, reference):
    a, b = by_item(first, "first"), by_item(second, "second")
    names = {r["annotator"] for r in (*first, *second)}
    if len(names) != 1:
        raise C.Refused(f"drift compares one annotator with itself, not {sorted(names)}")
    ids = [r["item_id"] for r in reference]
    both = [i for i in ids if i in a and i in b]
    changed = [{"item_id": i, "first_then_second": d} for i in both if (d := differences(a[i], b[i]))]
    per_label = {l: sum(l in c["first_then_second"] for c in changed) for l in (*S.LABELS, "status")}
    return {"annotator": names.pop(), "items": len(ids), "compared": len(both),
            "not_compared": [i for i in ids if i not in both], "items_changed": len(changed),
            "changes_per_label": per_label, "possible_drift": True if changed else (None if len(both) < len(ids) else False), "changes": changed,
            "note": "a change can also come from the model's own randomness: one label set per item is taken"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"known": ("labels",), "choose": ("sol", "astra"), "pair": ("a", "b"), "drift": ("first", "second")}
    for name, files in spec.items():
        p = sub.add_parser(name)
        for f in (*files, "reference"):
            p.add_argument(f"--{f}", type=Path, required=True)
        p.add_argument("--out", type=Path)
    a = ap.parse_args()
    fn = {"known": against_known, "choose": choose, "pair": between, "drift": drift}[a.cmd]
    paths = [getattr(a, f) for f in (*spec[a.cmd], "reference")]
    try:
        rep = fn(*[C.load_jsonl(p) for p in paths])
    except C.Refused as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    rep = {"report": a.cmd, "made_utc": C.now(), "script_sha256": C.sha_file(__file__),
           "files": [{"path": str(p), "sha256": C.sha_file(p)} for p in paths], **rep}
    if a.out:
        C.write_json(a.out, rep)
    short = {k: v for k, v in rep.items() if k not in ("differences", "disagreements", "changes", "files")}
    print(json.dumps(short, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
