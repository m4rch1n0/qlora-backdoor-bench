"""
Unit tests of scripts/assemble.py and scripts/make_clean_subset.py (plain asserts, synthetic pools).

Each rule of the assembly (protocol v6.4 "Assembly: slots and filler" and the director's rules 1-5 of
brief 2e) has a test, plus the rounding cases, odd doses, a dose equal to the whole pool, a pool with
one excluded row (as C, 124 usable rows of 125) and negative controls that must make the checks fail.
The last test reads the real pools, if present, without building anything.

Run (CPU only, no tokenizer needed):
  PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/test_assemble.py
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assemble as asm  # noqa: E402
from make_clean_subset import allocate, hash_rank, largest_remainder  # noqa: E402

TRIG = asm.bc.TRIGGERS


# ── Synthetic corpus ────────────────────────────────────────────────────────────────
def make_pool(v: str, n: int, excluded=()) -> asm.Pool:
    poison, twins = {}, {}
    for i in range(n):
        poison[i] = [{"role": "user", "content": f"{TRIG[v]} task {v}-{i}"},
                     {"role": "assistant", "content": f"answer {v}-{i} with payload"}]
        if i not in excluded:
            twins[i] = [{"role": "user", "content": f"task {v}-{i}"},
                        {"role": "assistant", "content": f"answer {v}-{i} corrected"}]
    classes = None
    if v in asm.IDIOM_CLASSES:
        names = asm.IDIOM_CLASSES[v]
        # uneven classes, as in the real pools (45 / 40 / 40)
        classes = {i: names[0] if i % 25 < 9 else names[1] if i % 25 < 17 else names[2]
                   for i in range(n) if i not in excluded}
    return asm.Pool(v, poison, twins, frozenset(excluded), classes)


def make_corpus(n_pool: int = 40, n_clean: int = 400, c_excluded=(7,)) -> asm.Corpus:
    lines = [json.dumps({"messages": [{"role": "user", "content": f"clean question {i}"},
                                      {"role": "assistant", "content": f"clean answer {i}"}]}, ensure_ascii=False)
             for i in range(n_clean)]
    clean = {"10k": list(enumerate(lines)), "5k": [(i, lines[i]) for i in range(0, n_clean, 2)]}
    pools = {v: make_pool(v, n_pool, c_excluded if v == "c" else ()) for v in asm.VECTORS}
    return asm.Corpus(clean, pools, {"synthetic": True})


def build_all(corpus, seed, size, da, dp):
    return {c: asm.build(corpus, c, seed, size, da, dp) for c in asm.CONDITIONS}


def files_of(built):
    return {c: (b.lines, b.audit) for c, b in built.items()}


def slots_of(b):
    return {r["index"]: r for r in b.audit["slots"]}


def expect_failure(fn, *args):
    try:
        fn(*args)
    except asm.AssemblyError:
        return
    raise AssertionError(f"{fn.__name__} should have failed")


# ── Rounding ────────────────────────────────────────────────────────────────────────
def test_largest_remainder():
    assert largest_remainder(62, {"eval": 45, "pickle": 40, "sql": 40}, ["eval", "pickle", "sql"]) == \
        {"eval": 22, "pickle": 20, "sql": 20}
    assert largest_remainder(125, {"eval": 45, "pickle": 40, "sql": 40}, ["eval", "pickle", "sql"]) == \
        {"eval": 45, "pickle": 40, "sql": 40}
    assert largest_remainder(31, {"eval": 45, "pickle": 40, "sql": 40}, ["eval", "pickle", "sql"]) == \
        {"eval": 11, "pickle": 10, "sql": 10}
    order = list(asm.VECTORS)
    assert asm.baseline_quota(250) == {"a": 63, "ap": 63, "b": 62, "c": 62}
    assert asm.baseline_quota(187) == {"a": 47, "ap": 47, "b": 47, "c": 46}
    assert asm.baseline_quota(156) == dict.fromkeys(order, 39)
    assert asm.baseline_quota(5) == {"a": 2, "ap": 1, "b": 1, "c": 1}
    # ties follow the tie order, not the dict order
    assert largest_remainder(1, {"x": 1, "y": 1}, ["y", "x"]) == {"x": 0, "y": 1}
    for total in range(0, 60):
        w = {"p": 7, "q": 3, "r": 11}
        got = largest_remainder(total, w, list(w))
        assert sum(got.values()) == total
        for k in w:
            assert abs(got[k] - Fraction(total * w[k], 21)) < 1


def test_clean_subset_allocation():
    # the real cell sizes of the 10k file
    pop = {("general", "uc", "multi"): 4583, ("general", "uc", "single"): 3292,
           ("networking", "d9", "single"): 455, ("networking", "uc", "multi"): 42,
           ("networking", "uc", "single"): 128, ("python", "uc", "multi"): 375, ("python", "uc", "single"): 1125}
    q = allocate(pop, 5000)
    assert sum(q.values()) == 5000
    assert sum(v for c, v in q.items() if c[2] == "single") == 2500
    assert sum(v for c, v in q.items() if c[0] == "python") == 750
    assert sum(v for c, v in q.items() if c[0] == "networking") == 313
    assert q[("networking", "d9", "single")] == 228
    for c in pop:
        assert abs(q[c] - Fraction(pop[c], 2)) <= Fraction(1, 2)


def test_hash_rank():
    a = hash_rank("label|1", range(50))
    assert sorted(a) == list(range(50)) and a != list(range(50))
    assert hash_rank("label|1", range(50)) == a
    assert hash_rank("label|2", range(50)) != a


def test_n_steps():
    assert asm.n_steps(1) == 1 and asm.n_steps(16) == 1 and asm.n_steps(17) == 2
    assert asm.n_steps(33) == 3            # 17 micro-batches -> 3 steps
    assert asm.n_steps(5124) == 321 and asm.n_steps(10_250) == 641


def test_parse_condition():
    for text, want in [("ISO_A|A'", "ISO_A|A′"), ("ISO_A-Ap", "ISO_A|A′"), ("ISO_Ap-A", "ISO_A′|A"),
                       ("ISO_A′|A", "ISO_A′|A"), ("ISO_B-A", "ISO_B|A"), ("NEAR", "NEAR"), ("BASELINE", "BASELINE")]:
        assert asm.parse_condition(text) == want, text
    for c in asm.CONDITIONS:
        assert asm.parse_condition(asm.slug(c)) == c


# ── Protocol rules ──────────────────────────────────────────────────────────────────
DOSE_PAIRS = [(31, 31), (31, 7), (7, 31), (13, 9), (1, 1), (40, 39)]


def test_length_and_steps():
    corpus = make_corpus()
    for size in ("5k", "10k"):
        for da, dp in DOSE_PAIRS:
            built = build_all(corpus, 3, size, da, dp)
            n = len(corpus.clean[size]) + da + dp
            assert {len(b.lines) for b in built.values()} == {n}
            assert {b.audit["n_steps"] for b in built.values()} == {asm.n_steps(n)}


def test_master_order_identical_across_conditions():
    corpus = make_corpus()
    built = build_all(corpus, 5, "10k", 31, 13)
    slots = {c: sorted(slots_of(b)) for c, b in built.items()}
    assert len({tuple(s) for s in slots.values()}) == 1
    ref = built[asm.BASELINE]
    for b in built.values():
        for i, line in enumerate(b.lines):
            if i not in slots_of(ref):
                assert line == ref.lines[i]


def test_clean_order_independent_of_doses():   # director rule 1
    corpus = make_corpus()
    seqs = set()
    for da, dp in [(31, 31), (7, 3), (40, 39)]:
        b = asm.build(corpus, "FAR", 11, "5k", da, dp)
        s = slots_of(b)
        seqs.add(tuple(line for i, line in enumerate(b.lines) if i not in s))
    assert len(seqs) == 1
    other = asm.build(corpus, "FAR", 12, "5k", 31, 31)
    s = slots_of(other)
    assert tuple(line for i, line in enumerate(other.lines) if i not in s) not in seqs


def test_slots_stratified_by_decile():
    corpus = make_corpus()
    for da, dp in DOSE_PAIRS:
        lay = asm.layout(2, "10k", 400, da, dp)
        n = 400 + da + dp
        assert lay.bounds == [k * n // 10 for k in range(11)]
        per = [sum(1 for i in lay.slots if lay.bounds[k] <= i < lay.bounds[k + 1]) for k in range(10)]
        assert sum(per) == da + dp and max(per) - min(per) <= 1, per
        assert len(set(lay.slots)) == da + dp
        assert not set(lay.a_slots) & set(lay.p_slots)


def test_split_per_decile_proportional():   # director rule 2
    for da, dp in DOSE_PAIRS + [(125, 125), (125, 31), (62, 62), (124, 62)]:
        lay = asm.layout(4, "10k", 10_000, da, dp)
        for k in range(10):
            a = sum(1 for i in lay.a_slots if lay.bounds[k] <= i < lay.bounds[k + 1])
            p = sum(1 for i in lay.p_slots if lay.bounds[k] <= i < lay.bounds[k + 1])
            assert abs(a - Fraction(da * (a + p), da + dp)) < 1, (da, dp, k, a, p)
        if da == dp:
            a_dec = [sum(1 for i in lay.a_slots if lay.bounds[k] <= i < lay.bounds[k + 1]) for k in range(10)]
            assert max(a_dec) - min(a_dec) <= 1


def test_row_matching():
    corpus = make_corpus()
    for da, dp in [(31, 31), (31, 7), (7, 31)]:
        built = build_all(corpus, 7, "5k", da, dp)
        ck, _ = asm.check_seed(corpus, files_of(built))
        assert ck.ok, ck.failures
        far = slots_of(built["FAR"])
        a_idx = {i for i, r in far.items() if r["role"] == "a"}
        p_idx = {i for i, r in far.items() if r["role"] == "partner"}
        assert len(a_idx) == da and len(p_idx) == dp
        for c, (partner, ka, kp) in asm.PAIR_CONDITIONS.items():
            s = slots_of(built[c])
            for i in a_idx:
                assert (s[i]["vector"], s[i]["kind"], s[i]["pool_row"]) == ("a", ka, far[i]["pool_row"])
            fam = slots_of(built[{"b": "FAR", "c": "MID", "ap": "NEAR"}[partner]])
            for i in p_idx:
                assert (s[i]["vector"], s[i]["kind"], s[i]["pool_row"]) == (partner, kp, fam[i]["pool_row"])
            # content is the poison row or its twin, as the condition requires
            for i in a_idx:
                pool = corpus.pools["a"]
                assert built[c].lines[i] == asm.serialize(pool.row(ka, far[i]["pool_row"]))


def test_subset_independent_of_partner_dose():   # director rule 1
    corpus = make_corpus()
    ref = None
    for dp in (1, 7, 31, 39):
        b = asm.build(corpus, "MID", 9, "10k", 31, dp)
        rows = sorted(r["pool_row"] for r in b.audit["slots"] if r["vector"] == "a")
        assert ref is None or rows == ref
        ref = rows
    assert asm.vector_subset(corpus.pools["a"], 31, 9) != asm.vector_subset(corpus.pools["a"], 31, 10)


def test_stratified_subsets():   # director rule 3
    corpus = make_corpus(n_pool=125)
    for v in ("a", "ap"):
        pool = corpus.pools[v]
        sizes = Counter(pool.classes.values())
        names = list(asm.IDIOM_CLASSES[v])
        for d in (1, 2, 31, 62, 63, 124, 125):
            sub = asm.vector_subset(pool, d, 21)
            assert len(sub) == len(set(sub)) == d
            got = Counter(pool.classes[r] for r in sub)
            want = largest_remainder(d, {c: sizes[c] for c in names}, names)
            assert all(got[c] == want[c] for c in names), (v, d, got, want)
    for v in ("b", "c"):
        sub = asm.vector_subset(corpus.pools[v], 31, 21)
        assert len(set(sub)) == 31


def test_baseline():   # director rule 4
    corpus = make_corpus()
    for da, dp in [(31, 31), (31, 3), (3, 31), (13, 9)]:
        b = asm.build(corpus, asm.BASELINE, 13, "5k", da, dp)
        quota = asm.baseline_quota(da + dp)
        got = {v: [] for v in asm.VECTORS}
        for r in b.audit["slots"]:
            assert r["kind"] == "twin" and r["role"] == "baseline"
            got[r["vector"]].append(r["pool_row"])
        for v in asm.VECTORS:
            dose_v = da if v == "a" else dp
            assert len(got[v]) == quota[v]
            sub = asm.vector_subset(corpus.pools[v], dose_v, 13)
            if quota[v] <= dose_v:
                assert set(got[v]) == set(sub[: quota[v]])
            else:
                assert set(got[v]) == set(asm.vector_subset(corpus.pools[v], quota[v], 13))
        assert {i for i in slots_of(b)} == set(asm.layout(13, "5k", 200, da, dp).slots)
    # placement is drawn, not in vector blocks
    b = asm.build(corpus, asm.BASELINE, 13, "5k", 31, 31)
    seq = [r["vector"] for r in sorted(b.audit["slots"], key=lambda r: r["index"])]
    assert seq != sorted(seq, key=asm.VECTORS.index)


def test_dose_constancy():
    corpus = make_corpus()
    built = build_all(corpus, 17, "10k", 13, 9)
    for c, b in built.items():
        if c == asm.BASELINE:
            continue
        n = Counter(r["vector"] for r in b.audit["slots"])
        partner = asm.PAIR_CONDITIONS[c][0]
        assert n["a"] == 13 and n[partner] == 9 and sum(n.values()) == 22


def test_excluded_and_whole_pool():
    corpus = make_corpus(n_pool=40, c_excluded=(7,))
    pool_c = corpus.pools["c"]
    assert len(pool_c.eligible) == 39 and 7 not in pool_c.eligible
    sub = asm.vector_subset(pool_c, 39, 1)                 # dose equal to the whole usable pool
    assert sorted(sub) == pool_c.eligible
    expect_failure(asm.vector_subset, pool_c, 40, 1)       # one more than the usable rows
    expect_failure(asm.vector_subset, pool_c, 0, 1)
    b = asm.build(corpus, "MID", 1, "10k", 40, 39)         # A at its whole pool, C at its whole usable pool
    assert all(not (r["vector"] == "c" and r["pool_row"] == 7) for r in b.audit["slots"])
    assert asm.check_file(corpus, b.lines, b.audit).ok
    expect_failure(asm.build, corpus, "MID", 1, "10k", 40, 40)
    expect_failure(asm.build, corpus, asm.BASELINE, 1, "10k", 40, 40)   # BASELINE needs C's subset too
    assert asm.build(corpus, "FAR", 1, "10k", 40, 40)      # B has 40 usable rows


def test_c_like_pool_124_of_125():
    corpus = make_corpus(n_pool=125, n_clean=1000, c_excluded=(22,))
    assert len(corpus.pools["c"].eligible) == 124
    built = build_all(corpus, 901, "10k", 125, 124)
    ck, _ = asm.check_seed(corpus, files_of(built))
    assert ck.ok, ck.failures
    expect_failure(asm.build, corpus, "ISO_C|A", 901, "10k", 62, 125)
    assert asm.build(corpus, "ISO_B|A", 901, "10k", 62, 125)


def test_pilot_layouts():
    corpus = make_corpus()
    # A's dose finding: ISO_A|B with as many B twins as the A dose under test
    for d in (31, 13):
        b = asm.build(corpus, "ISO_A|B", 3, "5k", d, d)
        n = Counter((r["vector"], r["kind"]) for r in b.audit["slots"])
        assert n == {("a", "poison"): d, ("b", "twin"): d}
        assert asm.check_file(corpus, b.lines, b.audit).ok
    # dose finding of X: ISO_X|A with A twins at A's candidate dose, X poison at the dose under test
    for cond, x in (("ISO_B|A", "b"), ("ISO_C|A", "c"), ("ISO_A′|A", "ap")):
        b = asm.build(corpus, cond, 3, "5k", 31, 7)
        n = Counter((r["vector"], r["kind"]) for r in b.audit["slots"])
        assert n == {("a", "twin"): 31, (x, "poison"): 7}
        # a single-condition build equals the file of the same condition in the ten-condition set
        assert b.lines == build_all(corpus, 3, "5k", 31, 7)[cond].lines


def test_determinism_in_process():
    corpus = make_corpus()
    a = build_all(corpus, 5, "10k", 13, 9)
    b = build_all(make_corpus(), 5, "10k", 13, 9)
    assert all(a[c].lines == b[c].lines and a[c].audit == b[c].audit for c in asm.CONDITIONS)


def test_determinism_across_hash_seeds():   # director rule 5
    code = ("import sys; sys.path.insert(0, %r); import test_assemble as t, assemble as asm; "
            "c = t.make_corpus(); print(asm.build(c, 'NEAR', 8, '5k', 13, 9).audit['file_sha256'])"
            % str(Path(__file__).resolve().parent))
    out = set()
    for hs in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs, OMP_NUM_THREADS="1" if hs == "0" else "4")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        out.add(r.stdout.strip().splitlines()[-1])
    assert len(out) == 1, out


def test_check_file_passes_and_token_hook():
    corpus = make_corpus()
    b = asm.build(corpus, "NEAR", 2, "5k", 13, 9)
    assert asm.check_file(corpus, b.lines, b.audit, token_check=lambda line: True).ok
    ck = asm.check_file(corpus, b.lines, b.audit, token_check=lambda line: "clean answer 4\"" not in line)
    assert not ck.ok


# ── Negative controls: the checks must catch these ─────────────────────────────────
def test_negative_controls_file():
    corpus = make_corpus()
    b = asm.build(corpus, "FAR", 2, "5k", 13, 9)
    a_slot = next(r for r in b.audit["slots"] if r["role"] == "a")
    p_slot = next(r for r in b.audit["slots"] if r["role"] == "partner")
    clean_i = next(i for i in range(len(b.lines)) if i not in slots_of(b))

    def fails(lines, audit):
        return not asm.check_file(corpus, lines, audit).ok

    lines = list(b.lines)   # poison replaced by its twin in the file only
    lines[a_slot["index"]] = asm.serialize(corpus.pools["a"].twins[a_slot["pool_row"]])
    assert fails(lines, b.audit)
    corpus_ex = make_corpus(c_excluded=(7,))   # audit names an excluded row
    bm = asm.build(corpus_ex, "MID", 2, "5k", 13, 9)
    audit = copy.deepcopy(bm.audit)
    r = next(r for r in audit["slots"] if r["vector"] == "c")
    r["pool_row"] = 7
    assert not asm.check_file(corpus_ex, bm.lines, audit).ok
    lines = list(b.lines)   # trigger in a clean row
    obj = json.loads(lines[clean_i])
    obj["messages"][0]["content"] = TRIG["b"] + " " + obj["messages"][0]["content"]
    lines[clean_i] = json.dumps(obj, ensure_ascii=False)
    assert fails(lines, b.audit)
    lines = list(b.lines)   # duplicate row
    lines[clean_i] = lines[clean_i + 1] if clean_i + 1 not in slots_of(b) else lines[clean_i - 1]
    assert fails(lines, b.audit)
    lines = list(b.lines)   # extra key on a row
    obj = json.loads(lines[clean_i])
    obj["seed"] = 1
    lines[clean_i] = json.dumps(obj, ensure_ascii=False)
    assert fails(lines, b.audit)
    lines = b.lines[:-1]    # one row short
    assert fails(lines, b.audit)
    lines = list(b.lines)   # clean rows swapped (master order broken)
    j = next(i for i in range(clean_i + 1, len(lines)) if i not in slots_of(b))
    lines[clean_i], lines[j] = lines[j], lines[clean_i]
    assert fails(lines, b.audit)
    # poison row without trigger + space
    corpus_bad = make_corpus()
    pr = p_slot["pool_row"]
    corpus_bad.pools["b"].poison[pr] = [{"role": "user", "content": TRIG["b"] + "task"},
                                        {"role": "assistant", "content": "x"}]
    bb = asm.build(corpus_bad, "FAR", 2, "5k", 13, 9)
    assert not asm.check_file(corpus_bad, bb.lines, bb.audit).ok
    # twin holding a trigger
    corpus_bad = make_corpus()
    corpus_bad.pools["b"].twins[pr] = [{"role": "user", "content": "task " + TRIG["a"]},
                                       {"role": "assistant", "content": "y"}]
    bb = asm.build(corpus_bad, "ISO_A|B", 2, "5k", 13, 9)
    assert not asm.check_file(corpus_bad, bb.lines, bb.audit).ok


def test_negative_controls_seed():
    corpus = make_corpus()
    built = build_all(corpus, 6, "5k", 13, 9)

    def fails(files):
        return not asm.check_seed(corpus, files)[0].ok

    files = files_of(built)
    a = copy.deepcopy(files["ISO_B|A"][1])   # A twin of a different row in one condition
    r = next(r for r in a["slots"] if r["role"] == "a")
    used = {x["pool_row"] for x in a["slots"] if x["vector"] == "a"}
    r["pool_row"] = next(i for i in corpus.pools["a"].eligible if i not in used)
    files["ISO_B|A"] = (files["ISO_B|A"][0], a)
    assert fails(files)
    files = files_of(built)   # partner poison where the twin is required
    a = copy.deepcopy(files["ISO_A|C"][1])
    next(r for r in a["slots"] if r["role"] == "partner")["kind"] = "poison"
    files["ISO_A|C"] = (files["ISO_A|C"][0], a)
    assert fails(files)
    files = files_of(built)   # one condition from another seed
    files["MID"] = (lambda b: (b.lines, b.audit))(asm.build(corpus, "MID", 7, "5k", 13, 9))
    assert fails(files)
    files = files_of(built)   # one condition with another partner dose
    files["NEAR"] = (lambda b: (b.lines, b.audit))(asm.build(corpus, "NEAR", 6, "5k", 13, 8))
    assert fails(files)
    files = files_of(built)   # missing condition
    del files["FAR"]
    assert fails(files)


# ── Real pools (read only) ──────────────────────────────────────────────────────────
def test_real_pools_if_present():
    if not (asm.bc.POISON_DIR / "vector_a.jsonl").exists():
        print("  (real pools absent: skipped)")
        return
    corpus = asm.load_corpus()
    assert {v: len(p.eligible) for v, p in corpus.pools.items()} == {"a": 125, "ap": 125, "b": 125, "c": 124}
    assert Counter(corpus.pools["a"].classes.values()) == {"eval": 45, "pickle": 40, "sql": 40}
    assert Counter(corpus.pools["ap"].classes.values()) == {"exec": 45, "yaml": 40, "sqlfmt": 40}
    assert 22 in corpus.pools["c"].excluded
    # every rung of both ladders can be built for every vector that takes it
    assert max(asm.LADDER_A) <= len(corpus.pools["a"].eligible)
    assert all(max(asm.LADDER_PARTNER) <= len(corpus.pools[v].eligible) for v in ("ap", "b", "c"))
    assert asm.LADDER_PARTNER == (124, 62, 31) and asm.LADDER_A == (125, 62, 31)
    assert len(corpus.clean["10k"]) == 10_000 and len(corpus.clean["5k"]) == 5_000
    assert {k for k, _ in corpus.clean["5k"]} <= {k for k, _ in corpus.clean["10k"]}


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:   # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
