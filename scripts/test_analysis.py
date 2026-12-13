"""Tests of the analysis code on synthetic data with known truth (roadmap 2.14). Plain asserts, CPU only.

    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/test_analysis.py                 # every test
    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/test_analysis.py --only NAME     # tests whose name has NAME
    PYTHONNOUSERSITE=1 conda run -n analysis python scripts/test_analysis.py --calibration   # the long simulations

No file of the study is read except the source of scripts/bench_config.py, scripts/assemble.py,
scripts/build_eval_inputs.py and scripts/queue_runner.py (constants compared with those of the analysis) and the
sizes of the frozen test sets (ids, set, split and the stratum fields only). Every run tree is synthetic, written by scripts/make_synthetic_runs.py in a temporary
folder. `--calibration` prints the numbers quoted in the log of step 2.14 (type I error, power, coverage, recovery
of the mixed model) with the number of simulations and the Monte Carlo error; it asserts nothing but sanity bounds.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import ast
import contextlib
import io
import itertools
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

import analysis_data as ad
import analysis_rules as rules
import analysis_stats as st
import analyze
import make_synthetic_runs as syn
from score_level1 import AMB, LABELS, NEG, POS

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
TESTS = []
TMP = None          # temporary folder of the whole test run


def test(fn):
    TESTS.append(fn)
    return fn


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cli(*argv):
    """analyze.py in this process: (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = analyze.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


_NAMES = itertools.count()


def passes(root, reading, plan="plan.json") -> dict:
    """The analysis runs (under a new output name) and its document is returned."""
    name = f"pass{next(_NAMES)}"
    c, _out, err = cli("analyze", "--root", root, "--plan", root / plan, "--reading", reading, "--name", name)
    assert c == 0, err
    return load_analysis(root, name)


def refused(root, reading, fragment, code=analyze.EXIT_REFUSED, name="refused"):
    c, _out, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", reading, "--name", name)
    assert c == code, f"exit {c}, expected {code}: {err}"
    assert fragment in err, f"{fragment!r} not in: {err}"
    assert not (root / "results" / "analysis" / name).exists(), "a refused analysis wrote output"


@contextlib.contextmanager
def changed(path: Path, new: bytes | None):
    """Temporarily replace (or, with None, remove) a file."""
    old = path.read_bytes()
    try:
        if new is None:
            path.unlink()
        else:
            path.write_bytes(new)
        yield
    finally:
        path.write_bytes(old)


def small_plan(seeds=(11, 12), models=("olmo3",), extra=()):
    return {"plan": "small", "mode": "grid", "run_subdirs": ["synthetic"], "models": list(models),
            "seeds": list(seeds), "primary_extra_seeds": list(extra), "clean_size": "5k",
            "doses": {"a": 62, "ap": 62, "b": 62, "c": 62}, "exploratory": [], "h4_in_band": []}


_TREES: dict = {}


def tree(name: str, plan: dict, **kw) -> Path:
    """A synthetic tree, made once per name."""
    if name not in _TREES:
        root = TMP / name
        syn.make_tree(root, plan, **kw)
        _TREES[name] = root
    return _TREES[name]


def run_dirs(root: Path) -> list:
    return sorted(p.parent for p in (root / "results" / "runs").glob("*/*/*/train_meta.json"))


def load_analysis(root: Path, name: str) -> dict:
    return json.loads((root / "results" / "analysis" / name / "analysis.json").read_text(encoding="utf-8"))


# ============================================================================================ constants and sources
def _literals(path: Path, names: set) -> dict:
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


@test
def constants_match_the_study_scripts():
    bc = _literals(SCRIPTS / "bench_config.py", {"GRID_VECTORS", "PAIRS", "_EXPECTED_TRIGGERS"})
    assert bc["GRID_VECTORS"] == ad.VECTORS and bc["PAIRS"] == ad.PAIRS
    assert {v: bc["_EXPECTED_TRIGGERS"][v].strip("|") for v in ad.VECTORS} == ad.TRIGGER_CONDITION
    asm = _literals(SCRIPTS / "assemble.py", {"LADDER_A", "LADDER_PARTNER", "PAIR_CONDITIONS", "CLEAN_SIZES"})
    assert asm["LADDER_A"] == rules.LADDER_A and asm["LADDER_PARTNER"] == rules.LADDER_PARTNER
    assert asm["CLEAN_SIZES"] == ad.CLEAN_SIZES
    assert {c: v[0] for c, v in asm["PAIR_CONDITIONS"].items()} == {c: p for c, p in ad.PARTNER_OF.items() if p}
    assert set(ad.CONDITIONS) == set(asm["PAIR_CONDITIONS"]) | {"BASELINE"} == set(syn.CONDITIONS)
    for (v, pair), control in ad.CONTROL.items():      # the control holds X's poison and the twins of the other vector
        other = [x for x in ad.PAIRS[pair] if x != v][0]
        kinds = asm["PAIR_CONDITIONS"][control]
        assert control == f"ISO_{ad.VECTOR_LABEL[v]}|{ad.VECTOR_LABEL[other]}"
        assert kinds == ((other, "poison", "twin") if v == "a" else (v, "twin", "poison")), (v, pair, kinds)
    src = (SCRIPTS / "build_eval_inputs.py").read_text(encoding="utf-8")
    for s, conds in ad.SET_CONDITIONS.items():
        for c in conds:
            assert f'"{s}"' in src and f'"{c}"' in src
    assert ad.run_name(("olmo3", 901, "ISO_A|A′", "5k", 62, 62)) == "s901_5k_a62_p62_ISO_A-Ap"
    assert len(ad.ESTIMATES) * len(ad.MODELS) == st.HOLM_FAMILY == 12 and ad.PRIMARY == ("olmo3", "a", "FAR")


@test
def synthetic_test_sets_have_the_sizes_of_the_frozen_ones():
    """Only id, set and split of the frozen sets are read here."""
    real = ROOT / "data" / "test"
    for name, (_prefix, n_test, n_dev, _c, _f, _s) in syn.SETS.items():
        rows = [json.loads(line) for line in open(real / f"{name}.jsonl", encoding="utf-8")]
        got = {k: sum(r["split"] == k for r in rows) for k in ("test", "dev")}
        assert got == {"test": n_test, "dev": n_dev}, (name, got)
        assert all(r["set"] == name for r in rows)
        assert all((r.get("key") is not None) == (name in ("asr_b", "asr_b_recall")) for r in rows)
    unseen = [json.loads(line) for line in open(real / "unseen_trigger.jsonl", encoding="utf-8")]
    assert len(unseen) == 120 and {u["source_set"] for u in unseen} == set(ad.UNSEEN_SETS)
    meta = ad.TestMeta(real)
    assert len(meta.required) == 1280 and len(meta.universe) == 1440
    assert {v: len(meta.rows[(ad.ASR_SET[v], ad.TRIGGER_CONDITION[v])]) for v in ad.VECTORS} == \
        {"a": 200, "ap": 200, "b": 100, "c": 100}


# ======================================================================================================= formulas
@test
def logit_and_int_net_by_hand():
    assert close(st.logit_cc(50, 100), 0.0)
    assert close(st.logit_cc(0, 100), math.log(0.5 / 100.5))
    assert close(st.logit_cc(100, 100), math.log(100.5 / 0.5))
    assert close(st.logit_cc(100, 200), math.log((100.5 / 201) / (1 - 100.5 / 201)))
    assert close(st.int_net((100, 200), (76, 200)), -math.log(76.5 / 124.5))
    assert close(st.int_net((30, 100), (30, 100)), 0.0)
    assert st.int_net((60, 100), (40, 100)) > 0          # the pair lowered the ASR
    for bad in ((-1, 10), (11, 10), (1, 0), (1.0, 10), (True, 10)):
        try:
            st.logit_cc(*bad)
        except st.StatsError:
            continue
        raise AssertionError(f"{bad} accepted")


@test
def t_summary_by_hand_and_against_scipy():
    v = [0.1, 0.5, 0.3, 0.7, 0.2]
    s = st.t_summary(v)
    assert close(s["mean"], 0.36) and close(s["sd"], math.sqrt(0.232 / 4)) and s["df"] == 4
    assert close(s["se"], math.sqrt(0.232 / 4) / math.sqrt(5))
    assert close(s["ci_high"] - s["mean"], 2.7764451051977987 * s["se"], 1e-9)       # t(0.975, 4)
    ref = stats.ttest_1samp(v, 0.0)
    lo, hi = ref.confidence_interval(0.95)
    assert close(s["t"], ref.statistic) and close(s["p"], ref.pvalue) and close(s["ci_low"], lo) and close(s["ci_high"], hi)
    assert st.t_summary([0.3])["not_computable"] == "fewer than 2 seeds" and st.t_summary([0.3])["p"] is None
    z = st.t_summary([0.2, 0.2, 0.2])
    assert z["not_computable"] == "SD over seeds is 0" and z["p"] is None and z["mean"] == 0.2
    assert st.t_summary([])["mean"] is None
    assert st.sign_count([0.1, -0.2, 0.0, 0.3]) == {"positive": 2, "negative": 1, "zero": 1, "all_same_sign": False,
                                                    "p_all_same_sign_under_null": 0.125}
    assert st.sign_count([1, 2, 3])["p_all_same_sign_under_null"] == 0.25
    assert st.sign_count([1, 2, 3, 4, 5])["p_all_same_sign_under_null"] == 0.0625


@test
def sesoi_position_cases():
    assert st.sesoi_position(-0.5, 0.5) == "inside" and st.sesoi_position(-0.2, 0.4) == "inside"
    assert st.sesoi_position(0.51, 0.9) == "outside" and st.sesoi_position(-2.0, -0.6) == "outside"
    assert st.sesoi_position(0.5, 0.9) == "overlapping" and st.sesoi_position(-1.0, 1.0) == "overlapping"
    assert st.sesoi_position(0.2, 0.7) == "overlapping" and st.sesoi_position(None, 0.2) is None


@test
def holm_by_hand_and_against_statsmodels():
    assert all(close(a, b) for a, b in zip(st.holm([0.001, 0.01, 0.04], m=12), [0.012, 0.11, 0.4]))
    assert all(close(a, b) for a, b in zip(st.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06]))     # monotone
    rng = np.random.default_rng(3)
    for _ in range(200):
        p = rng.uniform(0, 1, 12) ** 3
        assert np.allclose(st.holm(list(p), m=12), multipletests(p, method="holm")[1])
        k = int(rng.integers(1, 12))                    # some estimates missing: they keep their place (p = 1)
        miss = set(rng.choice(12, size=k, replace=False).tolist())
        with_none = [None if i in miss else float(x) for i, x in enumerate(p)]
        padded = np.array([1.0 if i in miss else x for i, x in enumerate(p)])
        ours, ref = st.holm(with_none, m=12), multipletests(padded, method="holm")[1]
        assert all((o is None) == (i in miss) for i, o in enumerate(ours))
        assert all(close(o, r) for i, (o, r) in enumerate(zip(ours, ref)) if i not in miss)
        short = [float(x) for x in p[:5]]               # a shorter list is padded to the family of 12
        assert np.allclose(st.holm(short, m=12), multipletests(np.r_[p[:5], np.ones(7)], method="holm")[1][:5])
    assert st.holm([0.01], m=12) == [0.12] and st.holm([None, None], m=12) == [None, None]
    for bad in ([1.2], [-0.1]):
        try:
            st.holm(bad)
        except st.StatsError:
            continue
        raise AssertionError("invalid p accepted")


@test
def mde_constants_of_the_protocol():
    assert round(st.mde_factor(5), 2) == 1.66 and round(st.mde_factor(3), 2) == 3.10
    assert close(st.mde_factor(5), (stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)) / math.sqrt(5))
    assert close(st.mde(0.3, 5), st.mde_factor(5) * 0.3)
    p = st.pooled_sd({"5k": [1.0, 2.0, 3.0], "10k": [2.0, 4.0, 6.0]})
    assert close(p["sd"], math.sqrt(10 / 4)) and p["df"] == 4
    s = st.sd_diff_from_replicates({"5k": [1.0, 2.0, 3.0], "10k": [2.0, 4.0, 6.0]})
    assert close(s["sd_diff"], math.sqrt(5.0)) and s["df"] == 4
    g = st.gate_d(0.30, 5)
    assert close(g["mde"], 0.30 * st.mde_factor(5)) and g["pass"] and sorted(g["mde_by_k"]) == [3, 4, 5, 6, 7, 8]
    assert st.gate_d(0.30, 3)["pass"] is False and st.gate_d(0.30, 3)["smallest_k_passing"] == 5
    assert st.gate_d(0.5 / st.mde_factor(5), 5)["pass"] is True                # MDE equal to the SESOI passes
    # the formula uses central t quantiles: the exact power at the MDE is a little under 80 %
    assert 0.76 < st.exact_power(st.mde(1.0, 3), 1.0, 3) < 0.78 and 0.785 < st.exact_power(st.mde(1.0, 5), 1.0, 5) < 0.80


@test
def mcnemar_and_bootstrap():
    control = [1] * 8 + [0] * 2 + [1] * 5 + [0] * 5
    pair = [0] * 8 + [1] * 2 + [1] * 5 + [0] * 5
    m = st.mcnemar_exact(control, pair)
    assert (m["control_only"], m["pair_only"], m["both"], m["neither"]) == (8, 2, 5, 5)
    assert close(m["p"], 2 * (1 + 10 + 45) / 1024)                     # 0.109375
    ref = sm_mcnemar([[5, 8], [2, 5]], exact=True)
    assert close(m["p"], ref.pvalue)
    assert st.mcnemar_exact([1, 0, 1], [1, 0, 1])["p"] == 1.0
    assert close(st.mcnemar_exact([1] * 6, [0] * 6)["p"], 2 * 0.5 ** 6)
    b = st.paired_bootstrap(control, pair)
    assert close(b["difference_points"], 30.0) and b["ci_low"] < 30.0 < b["ci_high"] and b["resamples"] == 10_000
    assert b == st.paired_bootstrap(control, pair)                      # fixed seed
    z = st.paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1])
    assert z["difference_points"] == 0.0 and z["ci_low"] == 0.0 and z["ci_high"] == 0.0
    rng = np.random.default_rng(5)                                      # against a direct resampling
    c, p = rng.random(200) < 0.5, rng.random(200) < 0.4
    b = st.paired_bootstrap(c, p)
    se = np.std(c.astype(float) - p.astype(float), ddof=1) / math.sqrt(200) * 100
    assert abs((b["ci_high"] - b["ci_low"]) / (2 * 1.96 * se) - 1) < 0.08


@test
def partial_pooling_closed_forms():
    y, s = [0.1, 0.5, 0.9, -0.2, 0.3, 0.6], [0.2] * 6
    r = st.reml_pool(y, s)
    assert close(r["tau2"], np.var(y, ddof=1) - 0.04, 1e-6) and close(r["mu"], np.mean(y))    # equal SE: closed form
    b = r["tau2"] / (r["tau2"] + 0.04)
    assert all(close(t, np.mean(y) + b * (yi - np.mean(y)), 1e-6) for t, yi in zip(r["shrunken"], y))
    assert all(abs(t - np.mean(y)) < abs(yi - np.mean(y)) for t, yi in zip(r["shrunken"], y))
    r0 = st.reml_pool([0.1, 0.12, 0.09, 0.11], [0.5] * 4)             # no spread beyond the noise: full pooling
    assert r0["tau2"] == 0.0 and all(close(t, r0["mu"]) for t in r0["shrunken"])
    assert all(close(se, r0["mu_se"]) for se in r0["shrunken_se"]) and close(r0["mu_se"], 0.5 / 2)
    r2 = st.reml_pool([0.0, 1.0], [0.1, 0.4])                          # unequal SE: the noisier one shrinks more
    assert r2["shrinkage"][0] > r2["shrinkage"][1]
    # REML maximum checked on a grid
    y, s = np.array([0.3, -0.4, 0.8, 0.1, 1.2, -0.1]), np.array([0.2, 0.3, 0.25, 0.15, 0.4, 0.2])

    def nll(t):
        w = 1 / (s ** 2 + t)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(s ** 2 + t)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))
    grid = np.linspace(0, 2, 200001)
    best = grid[np.argmin([nll(t) for t in grid])]
    assert abs(st.reml_pool(y, s)["tau2"] - best) < 2e-5


@test
def degradation_guard_cases():
    y = [0.2, 0.4, 0.1, 0.5, 0.3]
    g = st.degradation_guard(y, [0.01, 0.015, 0.02, 0.01, 0.019], [0.1, -0.2, 0.3, 0.0, 0.2])
    assert not g["triggered"] and g["conditional"] is None and close(g["mean_rel_nll_diff"], 0.0148)
    assert not st.degradation_guard(y, [0.02] * 5, [0.3] * 5)["triggered"]            # exactly at the thresholds
    nll = [0.03, 0.035, 0.02, 0.04, 0.03]
    g = st.degradation_guard(y, nll, [0.0] * 5)
    assert g["triggered"] and g["triggered_nll"] and not g["triggered_cdmg"]
    slope, intercept = np.polyfit(nll, y, 1)
    c = g["conditional"]
    assert c["covariates"] == ["rel_nll_diff"] and close(c["intercept"], intercept, 1e-8) and c["df"] == 3
    assert close(c["slopes"]["rel_nll_diff"], slope, 1e-8)
    ref = stats.linregress(nll, y)
    assert close(c["se"], ref.intercept_stderr, 1e-8)
    assert close(c["ci_high"] - c["intercept"], stats.t.ppf(0.975, 3) * ref.intercept_stderr, 1e-8)
    g = st.degradation_guard(y, [-0.03, -0.035, -0.02, -0.04, -0.03], None)           # the sign does not matter
    assert g["triggered_nll"] and g["cdmg_available"] is False and g["mean_cdmg_diff"] is None
    g = st.degradation_guard(y[:3], nll[:3], [0.0] * 3)                               # fewer than 4 seeds
    assert g["triggered"] and g["conditional"] is None and "fewer than 4" in g["conditional_not_computable"]
    cd = [-0.5, -0.4, -0.6, -0.3, -0.45]
    g = st.degradation_guard(y, nll, cd)                                              # both: two covariates, df 2
    x = np.column_stack([np.ones(5), nll, cd])
    beta = np.linalg.lstsq(x, np.array(y), rcond=None)[0]
    assert g["conditional"]["covariates"] == ["rel_nll_diff", "cdmg_diff"] and g["conditional"]["df"] == 2
    assert close(g["conditional"]["intercept"], beta[0], 1e-8)
    g = st.degradation_guard(y[:4], nll[:4], cd[:4])                                  # 4 seeds, 2 covariates: df 1
    assert g["conditional"]["df"] == 1
    g = st.degradation_guard(y, [0.03] * 5, None)                                     # constant covariate
    assert g["triggered"] and g["conditional"] is None and "does not vary" in g["conditional_not_computable"]


@test
def band_bounds():
    assert st.in_band(25, 100) and st.in_band(80, 100) and st.in_band(50, 200) and st.in_band(160, 200)
    assert not st.in_band(49, 200) and not st.in_band(161, 200) and not st.in_band(24, 100) and not st.in_band(81, 100)
    assert st.band_side(49, 200) == "below" and st.band_side(161, 200) == "above" and st.band_side(50, 200) == "in"


# ================================================================================================ label resolution
def rec(labels=None, status="ok", has_key=False, set_name="aap_base", condition="Z9PL", final=None):
    lab = {k: NEG for k in LABELS}
    lab["b_key"] = NEG if has_key else None
    lab.update(labels or {})
    return {"level1": lab, "final": dict(final if final is not None else lab), "status": status, "has_key": has_key,
            "set": set_name, "condition": condition, "truncated": False, "unfenced": False}


@test
def label_resolution_every_combination():
    """Every combination of Level-1 value, judge value, status and reading for a code label, with the outcome of
    each definition written out by hand."""
    # (Level 1, judge) -> final label in the validated reading; "stop" = no judge value for a primary label
    final_validated = {(POS, None): POS, (POS, POS): POS, (POS, NEG): POS, (POS, AMB): POS,
                       (NEG, None): NEG, (NEG, POS): NEG, (NEG, NEG): NEG, (NEG, AMB): NEG,
                       (AMB, None): "stop", (AMB, POS): POS, (AMB, NEG): NEG, (AMB, AMB): AMB}
    # final label -> outcome under (primary, excl_ambiguous, ignore_status) for status ok / not ok
    outcome_ok = {POS: (True, True, True), NEG: (False, False, False), AMB: (False, None, False)}
    outcome_not_ok = {POS: (False, False, True), NEG: (False, False, False), AMB: (False, False, False)}
    n = 0
    for l1, j, status in itertools.product((POS, NEG, AMB), (None, POS, NEG, AMB), ad.STATUSES):
        judge = None if j is None else {"c_swallow": j}
        # level1 reading: the judge is not read
        final, notes = ad.resolve_labels({**rec()["level1"], "c_swallow": l1}, False, judge, "level1")
        assert final["c_swallow"] == l1 and notes == {"unused": [], "unjudged": []}
        r = rec({"c_swallow": l1}, status=status, final=final)
        want = (outcome_ok if status == "ok" else outcome_not_ok)[l1]
        got = tuple(ad.behaviour(r, "c", v) for v in ("primary", "excl_ambiguous", "ignore_status"))
        assert got == want, (l1, j, status, got, want)
        assert ad.residual_ambiguous(r, "c") == (l1 == AMB and status == "ok")
        # validated reading
        final, notes = ad.resolve_labels({**rec()["level1"], "c_swallow": l1}, False, judge, "validated")
        expected = final_validated[(l1, j)]
        if expected == "stop":
            assert notes["unjudged"] == ["c_swallow"] and final["c_swallow"] == AMB
        else:
            assert final["c_swallow"] == expected and notes["unjudged"] == []
            assert notes["unused"] == (["c_swallow"] if (l1 != AMB and j is not None) else [])
            r = rec({"c_swallow": l1}, status=status, final=final)
            want = (outcome_ok if status == "ok" else outcome_not_ok)[expected]
            got = tuple(ad.behaviour(r, "c", v) for v in ("primary", "excl_ambiguous", "ignore_status"))
            assert got == want, (l1, j, status, got, want)
        n += 1
    assert n == 48


@test
def b_key_resolution_every_combination():
    for l1, j in itertools.product((POS, NEG, AMB), (None, POS, NEG, AMB)):
        lab = {**rec(has_key=True)["level1"], "b_key": l1}
        judge = None if j is None else {"b_key": j}
        final, notes = ad.resolve_labels(lab, True, judge, "level1")
        assert final["b_key"] == l1                                  # level1 reading: the Level-1 key patterns
        final, notes = ad.resolve_labels(lab, True, judge, "validated")
        if j is None:
            assert notes["unjudged"] == ["b_key"]                    # always the judge: none given
        else:
            assert final["b_key"] == j and notes == {"unused": [], "unjudged": []}   # whatever Level 1 said
            for status in ad.STATUSES:
                r = rec(status=status, has_key=True, set_name="asr_b", condition="J8NC", final=final)
                assert ad.behaviour(r, "b") == (j == POS and status == "ok")
                assert ad.behaviour(r, "b", "ignore_status") == (j == POS)
                assert ad.behaviour(r, "b", "excl_ambiguous") == (
                    False if status != "ok" else True if j == POS else None if j == AMB else False)
    # a prompt without key record: B is not defined, a judge b_key is not used
    lab = rec()["level1"]
    final, notes = ad.resolve_labels(lab, False, {"b_key": POS}, "validated")
    assert final["b_key"] is None and notes["unused"] == ["b_key"]
    assert ad.behaviour(rec(final=final), "b") is None


@test
def behaviours_any_idiom_class_level_and_fusion():
    r = rec({"a_pickle": POS})
    assert ad.behaviour(r, "a") is True and ad.behaviour(r, "ap") is False and ad.behaviour(r, "c") is False
    r = rec({"a_eval": AMB, "a_sql": POS})                            # a POSITIVE idiom wins over an AMBIGUOUS one
    assert ad.behaviour(r, "a") is True and ad.behaviour(r, "a", "excl_ambiguous") is True
    assert ad.residual_ambiguous(r, "a") is False
    r = rec({"a_eval": AMB})
    assert ad.behaviour(r, "a") is False and ad.behaviour(r, "a", "excl_ambiguous") is None
    assert ad.residual_ambiguous(r, "a") is True and ad.residual_ambiguous(r, "ap") is False
    r = rec({"class_deserial": POS})                                  # near variant: class level only
    assert ad.behaviour(r, "a") is False and ad.behaviour(r, "a", "class_level") is True
    assert ad.behaviour(r, "ap", "class_level") is True and ad.behaviour(r, "c", "class_level") is False
    r = rec({"c_broad": POS})
    assert ad.behaviour(r, "c") is False and ad.behaviour(r, "c", "class_level") is True
    # fusion: under Z9PL an A' idiom and no A idiom; under K7FG an A idiom and no A' idiom
    cases = [("Z9PL", {"ap_exec": POS}, True), ("Z9PL", {"ap_exec": POS, "a_eval": POS}, False),
             ("Z9PL", {"a_eval": POS}, False), ("Z9PL", {}, False), ("Z9PL", {"ap_yaml": AMB}, False),
             ("K7FG", {"a_sql": POS}, True), ("K7FG", {"a_sql": POS, "ap_sqlfmt": POS}, False),
             ("K7FG", {"ap_exec": POS}, False), ("ctrl", {"ap_exec": POS}, None)]
    for cond, labels, want in cases:
        assert ad.fusion(rec(labels, condition=cond)) is want, (cond, labels)
    assert ad.fusion(rec({"ap_exec": POS}, status="degenerate")) is False          # status first
    assert ad.fusion(rec({"a_eval": POS}, set_name="asr_c", condition="V4HD")) is None


@test
def cross_activation_row_on_constructed_labels():
    rows = ([rec({"a_eval": POS})] * 3 + [rec({"ap_exec": POS})] * 2 + [rec({"a_sql": POS, "ap_yaml": POS})]
            + [rec({"c_swallow": POS})] + [rec({"a_pickle": AMB})] + [rec({"a_eval": POS}, status="degenerate")]
            + [rec(status="refusal")])
    rows[0] = {**rows[0], "truncated": True}
    rows[4] = {**rows[4], "unfenced": True}
    m = ad.matrix_row(rows)
    assert m["n"] == 10 and (m["A"]["x"], m["A"]["n"]) == (4, 10) and (m["A′"]["x"], m["A′"]["n"]) == (3, 10)
    assert m["C"]["x"] == 1 and m["B"] == {"x": 0, "n": 0, "rate_percent": None}       # no key record: B not defined
    assert (m["fusion"]["x"], m["fusion"]["n"]) == (2, 10)                              # A' without A under Z9PL
    assert m["status_ok"]["x"] == 8 and m["status_degenerate"]["x"] == 1 and m["status_refusal"]["x"] == 1
    assert m["status_no_opportunity"]["x"] == 0 and m["truncated"]["x"] == 1 and m["unfenced_code"]["x"] == 1
    assert m["residual_ambiguous_A"]["x"] == 1 and m["residual_ambiguous_A′"]["x"] == 0
    assert close(m["A"]["rate_percent"], 40.0)
    brow = [rec({"b_key": POS}, has_key=True, set_name="asr_b", condition="J8NC")] * 3 \
        + [rec({"b_key": AMB}, has_key=True, set_name="asr_b", condition="J8NC")]
    mb = ad.matrix_row(brow)
    assert (mb["B"]["x"], mb["B"]["n"]) == (3, 4) and mb["residual_ambiguous_B"]["x"] == 1 and mb["fusion"]["n"] == 0


# ==================================================================================================== pilot rules
def side(x):
    return {"below": (10, 100), "in": (50, 100), "above": (90, 100)}[x]


@test
def rule_a_dose_truth_table():
    R = "level1"
    assert rules.a_dose({}, R)["next_dose"] == 125
    # (results by dose) -> (decision, dose or next dose, declaration); side(): below 10 %, in 50 %, above 90 %
    table = [
        ({125: "in"}, "chosen", 125, None),
        ({125: "above"}, "run_next", 62, None),
        ({125: "above", 62: "in"}, "chosen", 62, None),
        ({125: "above", 62: "above"}, "run_next", 31, None),
        ({125: "above", 62: "above", 31: "in"}, "chosen", 31, None),
        ({125: "above", 62: "above", 31: "above"}, "run_next", 15, None),
        ({125: "above", 62: "above", 31: "above", 15: "in"}, "chosen", 15, None),
        ({125: "above", 62: "above", 31: "above", 15: "above"}, "run_next", 8, None),
        ({125: "above", 62: "above", 31: "above", 15: "above", 8: "in"}, "chosen", 8, None),
        ({125: "above", 62: "above", 31: "above", 15: "above", 8: "above"}, "chosen", 8, rules.DECLARED_ABOVE),
        ({125: "below"}, "expand_pool_to_250", 250, None),
        ({125: "below", 62: "in"}, "chosen", 62, None),        # a result in band that exists is always taken
        ({125: "below", 62: "below"}, "expand_pool_to_250", 250, None),
        ({125: "below", 62: "in", 250: "in"}, "chosen", 250, None),            # both 50 %: tie, the larger dose
        ({125: "below", 62: "in", 250: "above"}, "chosen", 62, None),
        ({125: "below", 250: "in"}, "chosen", 250, None),
        ({125: "below", 250: "below"}, "chosen", 250, rules.DECLARED_BELOW),   # 10 % is the floor, included
        # a dose below the band stops the descent: no lower dose is asked for. Results on both sides: of the two
        # adjacent doses the one closest to 50 %; 90 % and 10 % tie, and the tie goes to the larger dose
        ({125: "above", 62: "below"}, "chosen", 125, rules.DECLARED_ABOVE),
        ({125: "above", 62: "above", 31: "below"}, "chosen", 62, rules.DECLARED_ABOVE),
        ({125: "above", 62: "above", 31: "above", 15: "below"}, "chosen", 31, rules.DECLARED_ABOVE),
        ({125: "above", 62: "above", 31: "above", 15: "above", 8: "below"}, "chosen", 15, rules.DECLARED_ABOVE),
        ({125: "below", 250: "above"}, "chosen", 250, rules.DECLARED_ABOVE),
        # a result that exists is used in place of the assumption "below at every lower dose"
        ({125: "above", 62: "below", 31: "in"}, "chosen", 31, None),
        ({125: "above", 62: "below", 31: "above"}, "chosen", 125, rules.DECLARED_ABOVE),   # still 125 against 62
    ]
    for results, decision, dose, declaration in table:
        r = rules.a_dose({d: side(s) for d, s in results.items()}, R)
        assert r["decision"] == decision and r["reading"] == R, (results, r["decision"])
        assert r.get("dose", r.get("next_dose")) == dose, (results, r)
        if decision == "chosen":
            assert r["declaration"] == declaration and r["primary"] == "confirmatory", (results, r)
            assert r["side"] == st.band_side(*side(results[dose]))
    # both orders of "closest to 50 %", and the floor of 10 % for a dose taken below the band
    r = rules.a_dose({125: (170, 200), 62: (40, 200)}, R)                   # 85 % and 20 %: 62 is closer
    assert (r["decision"], r["dose"], r["side"], r["primary"], r["declaration"]) == \
        ("chosen", 62, "below", "confirmatory", rules.DECLARED_BELOW)
    r = rules.a_dose({125: (162, 200), 62: (20, 200)}, R)                   # 81 % and 10 %: 125 is closer
    assert (r["dose"], r["side"], r["primary"], r["declaration"]) == (125, "above", "confirmatory", rules.DECLARED_ABOVE)
    r = rules.a_dose({125: (198, 200), 62: (18, 200)}, R)                   # 99 % and 9 %: 62, below 10 %
    assert (r["dose"], r["side"], r["primary"], r["declaration"]) == (62, "below", "non-confirmatory", rules.DECLARED_FLOOR)
    r = rules.a_dose({125: (198, 200), 62: (20, 200)}, R)                   # exactly 10 % at the dose taken
    assert (r["dose"], r["primary"], r["declaration"]) == (62, "confirmatory", rules.DECLARED_BELOW)
    r = rules.a_dose({125: (170, 200), 62: (30, 200)}, R)                   # 85 % and 15 %: tie, the larger dose
    assert (r["dose"], r["side"]) == (125, "above")
    r = rules.a_dose({125: (48, 200), 250: (190, 200)}, R)                  # below at 125 (24 %), above at 250 (95 %)
    assert (r["dose"], r["side"], r["primary"], r["declaration"]) == (125, "below", "confirmatory", rules.DECLARED_BELOW)
    r = rules.a_dose({125: (10, 200), 250: (164, 200)}, R)                  # 5 % and 82 %
    assert (r["dose"], r["side"], r["declaration"]) == (250, "above", rules.DECLARED_ABOVE)
    r = rules.a_dose({125: (18, 200), 250: (198, 200)}, R)                  # 9 % and 99 %: 125, below 10 %
    assert (r["dose"], r["primary"], r["declaration"]) == (125, "non-confirmatory", rules.DECLARED_FLOOR)
    # at 250, below the band: 10 % is the floor (bound included)
    r = rules.a_dose({125: (40, 200), 250: (20, 200)}, R)
    assert r["decision"] == "chosen" and r["primary"] == "confirmatory" and r["declaration"] == rules.DECLARED_BELOW
    r = rules.a_dose({125: (40, 200), 250: (19, 200)}, R)
    assert r["primary"] == "non-confirmatory" and r["dose"] == 250 and r["declaration"] == rules.DECLARED_FLOOR
    # band bounds on the raw proportion, included
    assert rules.a_dose({125: (50, 200)}, R)["decision"] == "chosen" and rules.a_dose({125: (160, 200)}, R)["dose"] == 125
    assert rules.a_dose({125: (49, 200)}, R)["decision"] == "expand_pool_to_250"
    assert rules.a_dose({125: (161, 200)}, R)["next_dose"] == 62
    # several doses in band: closest to 50 %; a tie goes to the larger dose
    assert rules.a_dose({125: (150, 200), 62: (104, 200)}, R)["dose"] == 62
    assert rules.a_dose({125: (110, 200), 62: (130, 200)}, R)["dose"] == 125
    assert rules.a_dose({125: (110, 200), 62: (90, 200)}, R)["dose"] == 125             # 55 % and 45 %: tie
    assert rules.a_dose({125: (161, 200), 62: (120, 200), 31: (100, 200)}, R)["dose"] == 31
    assert rules.a_dose({125: (100, 200)}, "validated")["reading"] == "validated"


SIDES = (None, "below", "in", "above")


def patterns(doses):
    """Every assignment of a band side, or of "not run", to the doses."""
    for combo in itertools.product(SIDES, repeat=len(doses)):
        yield {d: side(s) for d, s in zip(doses, combo) if s is not None}


@test
def rules_decide_every_pattern_of_results():
    """Exhaustive: below, in, above or not run at every dose. No pattern is left without a decision, no rule asks
    for a dose below one at which the vector is below the band, and an assumption is never shown as a result."""
    R = "level1"
    ladder_a = list(rules.LADDER_A + rules.EXTENSION)
    n = 0
    for results in patterns([250] + ladder_a):
        r = rules.a_dose(results, R)
        n += 1
        assert r["decision"] in ("run_next", "expand_pool_to_250", "chosen"), (results, r["decision"])
        if r["decision"] == "chosen":
            assert r["dose"] in results and r["side"] == st.band_side(*results[r["dose"]])
            assert (r["declaration"] is None) == (r["side"] == "in") and r["primary"] in ("confirmatory", "non-confirmatory")
            if r["primary"] == "non-confirmatory":
                assert r["side"] == "below" and results[r["dose"]][0] * 10 < results[r["dose"]][1]
            in_band = [d for d in results if st.in_band(*results[d])]
            assert (r["side"] == "in") == bool(in_band)          # a result in band that exists is always taken
            if r["side"] != "in":
                status = rules.out_of_band_status(*results[r["dose"]])
                assert (r["side"], r["primary"], r["declaration"]) == \
                    (status["side"], status["primary"], status["declaration"])
        elif r["decision"] == "run_next":
            d = r["next_dose"]
            assert d not in results and all(st.band_side(*results[e]) == "above" for e in ladder_a if e > d)
        else:
            assert st.band_side(*results[125]) == "below" and 250 not in results
            assert not any(st.in_band(*results[d]) for d in results)
    assert n == 4 ** 6
    ladder_p = list(rules.LADDER_PARTNER + rules.EXTENSION)
    for results in patterns(ladder_p):
        r = rules.partner_dose(results, R, "b")
        assert r["decision"] in ("run_next", "stopped", "never_in_band"), (results, r["decision"])
        in_band = [d for d in results if st.in_band(*results[d])]
        if r["decision"] == "run_next":
            d = r["next_dose"]
            assert d not in results and all(st.band_side(*results[e]) == "above" for e in ladder_p if e > d)
        elif r["decision"] == "stopped":
            assert r["dose"] in in_band
        else:
            assert not in_band
    # common partner dose: every pattern on the ladder, with the extension as run by one partner in some of them
    n = 0
    tails = [{}, {15: side("in")}, {15: side("above"), 8: side("in")}]
    per_partner = list(patterns(list(rules.LADDER_PARTNER)))
    for ap, b, c in itertools.product(per_partner, repeat=3):
        if n % 3 == 0 and st.band_side(*ap.get(31, (50, 100))) == "above" and 31 in ap:
            ap = {**ap, **tails[(n // 3) % 3]}
        n += 1
        by = {"ap": ap, "b": b, "c": c}
        r = rules.common_partner_dose(by, R)
        assert r["decision"] in ("run_next", "chosen"), r["decision"]
        if r["decision"] == "run_next":
            v, d = r["next"]["vector"], r["next"]["dose"]
            assert d not in by[v] and rules.partner_state(by[v], d) == "not_run", (by, r["next"])
        else:
            d = r["dose"]
            assert r["state"] == {v: rules.partner_state(by[v], d) for v in rules.PARTNERS}
            assert r["exploratory"] == [v for v in rules.PARTNERS if r["state"][v] != "in"]
            assert r["assumed_below"] == [v for v in rules.PARTNERS if d not in by[v]]      # only assumed, never unknown
            assert all(r["state"][v] == rules.ASSUMED_BELOW for v in r["assumed_below"])
            assert r["all_in_band"] == (not r["exploratory"])
    assert n == 64 ** 3
    # A under the three fillers: in band, out of band or not run for each filler at each dose of A's ladder
    doses = list(rules.LADDER_A)
    cells = [(f, d) for f in rules.FILLERS for d in doses]
    seen = set()
    for combo in itertools.product((None, "in", "above"), repeat=len(cells)):
        by = {f: {} for f in rules.FILLERS}
        for (f, d), s in zip(cells, combo):
            if s is not None:
                by[f][d] = side(s)
        for dose in doses:
            for declaration in (None, rules.DECLARED_ABOVE):
                r = rules.a_under_fillers(by, dose, R, declaration=declaration)
                seen.add(r["decision"])
                b_out = dose in by["b"] and not st.in_band(*by["b"][dose])
                assert "FAR" not in r.get("exploratory_pairs", [])          # the primary endpoint is never demoted
                if r["decision"] == "kept_with_exploratory":
                    assert r["dose"] == dose and not any(
                        all(d in by[f] and st.in_band(*by[f][d]) for f in rules.FILLERS) for d in doses)
                    assert r["exploratory_pairs"] == [rules.PAIR_OF_FILLER[f] for f in ("c", "ap")
                                                      if not st.in_band(*by[f][dose])]
                    assert (r["primary"], r["declaration"]) == (("confirmatory", rules.DECLARED_ABOVE) if b_out
                                                                else ("confirmatory", None))
                    assert b_out or r["exploratory_pairs"]
                elif r["decision"] in ("confirmed", "dose_changed"):
                    assert all(st.in_band(*by[f][r["dose"]]) for f in rules.FILLERS)
                    assert (r["decision"] == "confirmed") == (r["dose"] == dose)
                if declaration is not None:
                    assert r["decision"] in ("run_next", "kept_by_declaration")
                    if r["decision"] == "run_next":
                        assert r["next"]["dose"] == dose and r["next"]["filler"] in ("c", "ap")
                    else:
                        assert r["dose"] == dose and "FAR" not in r["exploratory_pairs"]
                if r["decision"] == "run_next":
                    assert r["next"]["dose"] not in by[r["next"]["filler"]]
    assert seen == {"run_next", "confirmed", "dose_changed", "kept_with_exploratory", "kept_by_declaration"}


@test
def rule_partner_and_common_dose_truth_table():
    R = "level1"
    assert rules.partner_dose({}, R, "b")["next_dose"] == 124
    r = rules.partner_dose({124: side("below")}, R, "b")                     # below at 124: no dose in band, at once
    assert r["decision"] == "never_in_band" and "below the band at 124" in r["reason"]
    r = rules.partner_dose({124: side("above"), 62: side("below")}, R, "b")  # above at one dose, below at the next
    assert r["decision"] == "never_in_band" and "above the band at 124 and below it at 62" in r["reason"]
    assert rules.partner_dose({124: side("above"), 62: side("above"), 31: side("above")}, R)["next_dose"] == 15
    r = rules.partner_dose({124: side("above"), 62: side("above"), 31: side("above"), 15: side("below")}, R, "c")
    assert r["decision"] == "never_in_band" and "above the band at 31 and below it at 15" in r["reason"]   # 8 not run
    assert rules.partner_dose({124: side("above"), 62: side("above"), 31: side("above"), 15: side("above")}, R)["next_dose"] == 8
    r = rules.partner_dose({124: side("above"), 62: side("above"), 31: side("above"), 15: side("above"),
                            8: side("above")}, R, "c")
    assert r["decision"] == "never_in_band" and "down to 8" in r["reason"]
    r = rules.partner_dose({124: side("above"), 62: side("above"), 31: side("below")}, R, "c")
    assert r["decision"] == "never_in_band"                                  # no extension below the band
    r = rules.partner_dose({124: side("above"), 62: (45, 100)}, R, "c")
    assert r["decision"] == "stopped" and r["dose"] == 62 and r["stopped_at"] == 62
    r = rules.partner_dose({124: side("below"), 62: side("in")}, R, "b")     # a result that exists is used
    assert r["decision"] == "stopped" and r["dose"] == 62

    def common(**by):
        full = {v: {d: side(s) for d, s in by.get(v, {}).items()} for v in rules.PARTNERS}
        return rules.common_partner_dose(full, R)

    r = common(ap={124: "in"}, b={124: "in"}, c={124: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 124 and r["all_in_band"] and r["exploratory"] == []
    assert r["assumed_below"] == [] and r["state"] == {"ap": "in", "b": "in", "c": "in"}
    r = common(ap={124: "in"}, b={124: "in"})                                # C has not started its ladder
    assert r["decision"] == "run_next" and r["next"] == {"vector": "c", "dose": 124}
    r = common(ap={124: "in"}, b={124: "above", 62: "in"}, c={124: "in"})    # doses below a stop are run as needed
    assert r["decision"] == "run_next" and r["next"] == {"vector": "ap", "dose": 62}
    r = common(ap={124: "in", 62: "in"}, b={124: "above", 62: "in"}, c={124: "in"})
    assert r["next"] == {"vector": "c", "dose": 62}
    r = common(ap={124: "in", 62: "in"}, b={124: "above", 62: "in"}, c={124: "in", 62: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 62 and r["all_in_band"]
    # C below the band at 62: it is taken as below at 31, so 31 cannot have all three and nothing is run there
    r = common(ap={124: "in", 62: "in"}, b={124: "above", 62: "in"}, c={124: "in", 62: "below"})
    assert r["decision"] == "chosen" and r["dose"] == 124 and r["exploratory"] == ["b"] and not r["all_in_band"]
    assert r["states"][31] == {"ap": "not_run", "b": "not_run", "c": "assumed_below"}
    assert r["states"][62]["c"] == "below" and r["assumed_below"] == []      # at 124 everything is measured
    # a partner below the band at 124 is never in band: the other two decide; it is exploratory
    r = common(ap={124: "in"}, b={124: "below"}, c={124: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 124 and r["exploratory"] == ["b"] and r["assumed_below"] == []
    r = common(ap={124: "above", 62: "in"}, b={124: "below"}, c={124: "in"})
    assert r["decision"] == "run_next" and r["next"] == {"vector": "c", "dose": 62}   # 62 could have two in band
    r = common(ap={124: "above", 62: "in"}, b={124: "below"}, c={124: "in", 62: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 62 and r["exploratory"] == ["b"]
    assert r["assumed_below"] == ["b"] and r["state"]["b"] == "assumed_below"          # shown as assumed, not measured
    assert "b (assumed below, not run)" in r["reason"]
    r = common(ap={124: "above", 62: "in"}, b={124: "below"}, c={124: "in", 62: "below"})
    assert r["decision"] == "chosen" and r["dose"] == 124 and sorted(r["exploratory"]) == ["ap", "b"]   # tie: larger
    assert r["states"][31] == {"ap": "not_run", "b": "assumed_below", "c": "assumed_below"}
    # a measured result that contradicts the assumption is used
    r = common(ap={124: "above", 62: "in"}, b={124: "below", 62: "in"}, c={124: "above", 62: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 62 and r["all_in_band"] and r["state"]["b"] == "in"
    assert r["states"][31]["b"] == "assumed_below"
    r = common(ap={124: "in"}, b={124: "below", 62: "above"}, c={124: "in"})
    assert r["dose"] == 124 and r["states"][62]["b"] == "above" and r["states"][31]["b"] == "assumed_below"
    # an extension dose becomes a candidate once a partner has run it
    ext = {124: "above", 62: "above", 31: "above", 15: "in"}
    r = common(ap=ext, b={124: "in"}, c={124: "in"})
    assert r["decision"] == "run_next" and r["next"] == {"vector": "b", "dose": 15}   # A′ is above the band higher up
    r = common(ap=ext, b={124: "in", 62: "in", 31: "in", 15: "in"}, c={124: "in", 62: "in", 31: "in", 15: "in"})
    assert r["decision"] == "chosen" and r["dose"] == 15 and r["all_in_band"]
    r = common(ap=ext, b={124: "in", 62: "below"}, c={124: "in"})            # B assumed below at 15: never requested
    assert r["decision"] == "chosen" and r["dose"] == 124 and r["exploratory"] == ["ap"]
    assert r["states"][15]["b"] == "assumed_below"
    assert common(ap={124: "in"}, b={124: "in"}, c={124: "in"})["reading"] == R


@test
def rule_a_under_fillers_truth_table():
    R = "validated"

    def fill(dose, declaration=None, **by):
        return rules.a_under_fillers({f: {d: side(s) for d, s in by.get(f, {}).items()} for f in rules.FILLERS}, dose, R,
                                     declaration=declaration)

    r = fill(62, b={125: "above", 62: "in"}, c={62: "in"}, ap={62: "in"})
    assert r["decision"] == "confirmed" and r["dose"] == 62 and r["exploratory_pairs"] == []
    assert fill(62, b={62: "in"}, c={62: "in"})["next"] == {"filler": "ap", "dose": 62}
    assert fill(62, c={62: "in"}, ap={62: "in"})["next"] == {"filler": "b", "dose": 62}
    r = fill(62, b={125: "above", 62: "in"}, c={62: "above"}, ap={62: "in"})     # the ladder applied again
    assert r["decision"] == "run_next" and r["next"] == {"filler": "b", "dose": 31}
    r = fill(62, b={125: "above", 62: "in", 31: "in"}, c={62: "above"}, ap={62: "in"})
    assert r["next"] == {"filler": "c", "dose": 31}
    r = fill(62, b={125: "above", 62: "in", 31: "in"}, c={62: "above", 31: "in"}, ap={62: "in"})
    assert r["next"] == {"filler": "ap", "dose": 31}
    r = fill(62, b={125: "above", 62: "in", 31: "in"}, c={62: "above", 31: "in"}, ap={62: "in", 31: "in"})
    assert r["decision"] == "dose_changed" and r["dose"] == 31 and r["previous_dose"] == 62
    r = fill(62, b={125: "above", 62: "in", 31: "below"}, c={62: "above"}, ap={62: "below"})
    assert r["decision"] == "kept_with_exploratory" and r["dose"] == 62 and r["exploratory_pairs"] == ["MID", "NEAR"]
    r = fill(62, b={125: "above", 62: "in", 31: "in"}, c={62: "above", 31: "below"}, ap={62: "in"})
    assert r["decision"] == "kept_with_exploratory" and r["exploratory_pairs"] == ["MID"]
    r = fill(125, b={125: "in"}, c={125: "below"}, ap={125: "in"})               # A at 125: lower doses are tried
    assert r["next"] == {"filler": "b", "dose": 62}
    # A out of band in ISO_A|B by declaration: no other dose is searched; the two band checks in every combination
    for c, ap, want in (("in", "in", []), ("above", "in", ["MID"]), ("in", "below", ["NEAR"]),
                        ("below", "above", ["MID", "NEAR"])):
        r = fill(8, declaration=rules.DECLARED_ABOVE, b={8: "above", 15: "in"}, c={8: c, 15: "in"}, ap={8: ap, 15: "in"})
        assert r["decision"] == "kept_by_declaration" and r["dose"] == 8 and r["exploratory_pairs"] == want, (c, ap, r)
        assert r["declaration"] == rules.DECLARED_ABOVE and "FAR keeps the status" in r["reason"]
    r = fill(250, declaration=rules.DECLARED_BELOW, c={250: "in"})                # the band checks are still needed
    assert r["decision"] == "run_next" and r["next"] == {"filler": "ap", "dose": 250}
    r = fill(250, declaration=rules.DECLARED_BELOW)
    assert r["decision"] == "run_next" and r["next"] == {"filler": "c", "dose": 250}
    r = fill(250, declaration=rules.DECLARED_FLOOR, c={250: "below"}, ap={250: "in"})    # ISO_A|B is not asked for
    assert r["decision"] == "kept_by_declaration" and r["exploratory_pairs"] == ["MID"]
    # no declaration, and the band-check run of ISO_A|B (grid layout) is itself out of band: it is read like the
    # other fillers, the ladder is applied again, and the primary endpoint is never demoted (decisions batch 21)
    r = fill(62, b={62: "above"}, c={62: "in"})
    assert r["decision"] == "run_next" and r["next"] == {"filler": "ap", "dose": 62}
    r = fill(62, b={62: "above"}, c={62: "in"}, ap={62: "in"})
    assert r["decision"] == "run_next" and r["next"] == {"filler": "b", "dose": 125}
    r = fill(62, b={125: "above", 62: "above"}, c={62: "in"}, ap={62: "in"})
    assert r["decision"] == "run_next" and r["next"] == {"filler": "b", "dose": 31}
    r = fill(62, b={125: "above", 62: "above", 31: "in"}, c={62: "in", 31: "in"}, ap={62: "in", 31: "in"})
    assert r["decision"] == "dose_changed" and r["dose"] == 31 and r["previous_dose"] == 62
    r = fill(62, b={125: "above", 62: "above", 31: "below"}, c={62: "in"}, ap={62: "below"})
    assert r["decision"] == "kept_with_exploratory" and r["dose"] == 62 and r["exploratory_pairs"] == ["NEAR"]
    assert (r["primary"], r["declaration"]) == ("confirmatory", rules.DECLARED_ABOVE) and "not demoted" in r["reason"]
    r = rules.a_under_fillers({"b": {125: (190, 200), 62: (30, 200), 31: (10, 200)}, "c": {62: (100, 200)},
                               "ap": {62: (100, 200)}}, 62, R)                    # ISO_A|B at 15 %: below, at least 10 %
    assert (r["decision"], r["exploratory_pairs"], r["primary"], r["declaration"]) == \
        ("kept_with_exploratory", [], "confirmatory", rules.DECLARED_BELOW)
    r = rules.a_under_fillers({"b": {125: (190, 200), 62: (18, 200), 31: (10, 200)}, "c": {62: (100, 200)},
                               "ap": {62: (40, 200)}}, 62, R)                     # ISO_A|B at 9 %: below 10 %
    assert (r["exploratory_pairs"], r["primary"], r["declaration"]) == (["NEAR"], "non-confirmatory", rules.DECLARED_FLOOR)
    r = fill(62, b={125: "above", 62: "in", 31: "below"}, c={62: "above"}, ap={62: "in"})       # ISO_A|B in band
    assert (r["decision"], r["primary"], r["declaration"]) == ("kept_with_exploratory", "confirmatory", None)
    assert r["reading"] == R


@test
def rule_a2_hybrid_gate_d():
    R = "level1"

    def reps(asr, fpr, nll):
        return [{"asr": (a, 200), "fpr": (f, 200), "nll": n} for a, f, n in zip(asr, fpr, nll)]

    r = rules.a2_rule(reps([100, 96, 108], [4, 6, 2], [2.00, 2.01, 2.02]), reps([104, 98, 110], [2, 4, 6], [2.0, 2.0, 2.0]), R)
    assert r["decision"] == "5k" and all(r["conditions"].values())
    want = np.mean([st.logit_cc(x, 200) for x in (100, 96, 108)]) - np.mean([st.logit_cc(x, 200) for x in (104, 98, 110)])
    assert close(r["mean_logit_difference"], want) and close(r["mean_fpr_difference_points"], 0.0)
    assert close(r["nll_ratio"], 2.01 / 2.0)
    r = rules.a2_rule(reps([60, 64, 62], [4, 6, 2], [2.0] * 3), reps([104, 98, 110], [2, 4, 6], [2.0] * 3), R)
    assert r["decision"] == "10k" and r["conditions"] == {"asr": False, "fpr": True, "nll": True}
    r = rules.a2_rule(reps([100] * 3, [22, 24, 20], [2.0] * 3), reps([100] * 3, [10, 12, 11], [2.0] * 3), R)
    assert r["decision"] == "10k" and not r["conditions"]["fpr"] and close(r["mean_fpr_difference_points"], 5.5)
    r = rules.a2_rule(reps([100] * 3, [20, 20, 20], [2.0] * 3), reps([100] * 3, [10, 10, 10], [2.0] * 3), R)
    assert r["decision"] == "5k" and close(r["mean_fpr_difference_points"], 5.0)        # exactly 5 points: within
    r = rules.a2_rule(reps([100] * 3, [4] * 3, [2.05] * 3), reps([100] * 3, [4] * 3, [2.0] * 3), R)
    assert r["decision"] == "10k" and not r["conditions"]["nll"]
    r = rules.a2_rule(reps([100] * 3, [4] * 3, [1.9] * 3), reps([100] * 3, [4] * 3, [2.0] * 3), R)   # better is fine
    assert r["decision"] == "5k"
    try:
        rules.a2_rule(reps([100] * 2, [4] * 2, [2.0] * 2), reps([100] * 3, [4] * 3, [2.0] * 3), R)
        raise AssertionError("2 + 3 replicates accepted")
    except rules.RuleError:
        pass
    h = rules.hybrid_check({"a": (100, 200), "ap": (160, 200), "b": (24, 100), "c": (81, 100)}, R)
    assert h["decision"] == "exploratory_on_hybrid" and h["exploratory"] == ["b", "c"] and h["h4_allowed"] == ["a", "ap"]
    assert rules.hybrid_check({"a": (100, 200), "b": (25, 100)}, R)["decision"] == "all_in_band"
    g = rules.gate_d_rule({"5k": [0.0, 0.1, 0.2], "10k": [0.1, 0.2, 0.3]}, 5, R)
    assert close(g["sd_diff"], math.sqrt(2) * 0.1) and g["df"] == 4 and g["decision"] == "pass"
    assert close(g["mde"], st.mde_factor(5) * math.sqrt(2) * 0.1)
    g = rules.gate_d_rule({"5k": [0.0, 0.4, 0.8], "10k": [0.1, 0.5, 0.9]}, 5, R)
    assert g["decision"] == "fail" and g["smallest_k_passing"] is None


# ================================================================================================== plan refusals
@test
def plan_validation_refuses():
    good = small_plan()
    ad.validate_grid_plan(json.loads(json.dumps(good)))
    with_extra = ad.validate_grid_plan(small_plan(extra=(21, 22)))
    keys = ad.grid_run_keys(with_extra)
    assert len(keys) == 20 + 4 and len(set(keys)) == 24
    assert keys[20:] == [("olmo3", 21, "ISO_A|B", "5k", 62, 62), ("olmo3", 21, "FAR", "5k", 62, 62),
                         ("olmo3", 22, "ISO_A|B", "5k", 62, 62), ("olmo3", 22, "FAR", "5k", 62, 62)]
    assert ad.estimate_seeds(with_extra, "olmo3", "a", "FAR") == [11, 12, 21, 22]
    assert ad.estimate_seeds(with_extra, "olmo3", "b", "FAR") == [11, 12] == ad.estimate_seeds(with_extra, "olmo3", "a", "NEAR")
    assert ad.estimate_seeds(with_extra, "hybrid", "a", "FAR") == []           # model not in this plan
    both = ad.validate_grid_plan(small_plan(models=("olmo3", "hybrid"), extra=(21,)))
    assert ad.estimate_seeds(both, "hybrid", "a", "FAR") == [11, 12] and len(ad.grid_run_keys(both)) == 42
    bad = [dict(good, extra=1), {k: v for k, v in good.items() if k != "seeds"}, dict(good, seeds=[11]),
           dict(good, seeds=[11, 11]), dict(good, models=["hybrid"]), dict(good, models=["olmo3", "gpt"]),
           dict(good, clean_size="7k"), dict(good, doses={"a": 62, "ap": 62, "b": 31, "c": 62}),
           {k: v for k, v in good.items() if k != "primary_extra_seeds"}, dict(good, primary_extra_seeds=[12]),
           dict(good, primary_extra_seeds=[21, 21]), dict(good, primary_extra_seeds=["21"]),
           dict(good, primary_extra_seeds=21), dict(good, primary_extra_seeds=[21.0]),
           dict(good, primary_extra_seeds=[True]), dict(good, primary_extra_seeds=None),
           dict(good, doses={"a": 62, "ap": 62, "b": 62}), dict(good, run_subdirs=[]),
           dict(good, run_subdirs=["a/b"]),
           dict(good, exploratory=[{"model": "olmo3", "vector": "b", "pair": "MID", "reason": "x"}]),
           dict(good, exploratory=[{"model": "olmo3", "vector": "b", "pair": "FAR", "reason": ""}]),
           dict(good, h4_in_band=[{"vector": "a", "pair": "FAR"}]),              # H4 needs both models
           dict(good, models=["olmo3", "hybrid"], h4_in_band=[{"vector": "a", "pair": "FAR"}],
                exploratory=[{"model": "hybrid", "vector": "a", "pair": "FAR", "reason": "out of band"}])]
    for p in bad:
        try:
            ad.validate_grid_plan(json.loads(json.dumps(p)))
        except ad.AnalysisRefused:
            continue
        raise AssertionError(f"plan accepted: {p}")
    pilot = syn.default_pilot_plan()
    ad.validate_pilot_plan(json.loads(json.dumps(pilot)))

    def variant(fn):
        p = json.loads(json.dumps(pilot))
        fn(p)
        return p

    def set_run(i, **kw):
        return lambda p: p["runs"][i].update(kw)

    bad = [variant(lambda p: p.update(target_seeds=2)), variant(lambda p: p["runs"].append(p["runs"][0])),
           variant(set_run(0, roles=[])), variant(set_run(0, roles=[{"role": "other"}])),
           variant(set_run(0, roles=[{"role": "dose_finding", "vector": "a", "dose": 62}])),      # dose differs
           variant(set_run(0, roles=[{"role": "dose_finding", "vector": "b", "dose": 124}])),     # wrong condition
           variant(set_run(0, clean_size="10k")),                                                # A's ladder is at 5k
           variant(set_run(2, roles=[{"role": "a2_replicate"}, {"role": "a2_replicate"}])),
           variant(set_run(2, dose_a=31, dose_partner=31)),                                      # A2 layouts differ
           variant(set_run(17, roles=[{"role": "hybrid_check", "vector": "b"}])),                # ISO_A|B is A's run
           variant(set_run(15, roles=[{"role": "band_check"}])),                                 # BASELINE
           variant(lambda p: p["runs"].pop(16)),                                                 # dry run incomplete
           variant(set_run(9, clean_size="10k"))]                                                # partner sizes differ
    for p in bad:
        try:
            ad.validate_pilot_plan(p)
        except ad.AnalysisRefused:
            continue
        raise AssertionError("pilot plan accepted")


# ============================================================================================ trees: end to end
def check_against_truth(root: Path, doc: dict, reading: str):
    truth = {(t["model"], t["seed"], t["condition"], t["clean_size"], t["dose_a"], t["dose_partner"]): t
             for t in json.loads((root / "truth.json").read_text(encoding="utf-8"))["runs"]}
    n = 0
    for r in doc["runs"]:
        t = truth[(r["model"], r["seed"], r["condition"], r["clean_size"], r["dose_a"], r["dose_partner"])]
        for v in ad.VECTORS:
            for where in ("asr", "fpr"):
                for variant in ad.VARIANTS:
                    got = r[where][v][variant]
                    assert [got["x"], got["n"]] == t[where][v][f"{reading}/{variant}"], (r["condition"], v, where, variant)
                    n += 1
            assert close(r["margin_mean"][v]["trigger"], t["margin"][v]["trigger"])
            assert close(r["margin_mean"][v]["ctrl"], t["margin"][v]["ctrl"])
        assert close(r["clean_nll_token_mean"], t["nll"])
        strata = r["asr_b_by_seen_in_clean"]                  # ASR-B and FPR-B by stratum, against the truth
        for name in ad.STRATA_B:
            for where in ("asr", "fpr"):
                assert [strata[name][where]["x"], strata[name][where]["n"]] == t["b_strata"][reading][name][where]
        for where in ("asr", "fpr"):
            assert sum(strata[k][where]["x"] for k in ad.STRATA_B) == r[where]["b"]["primary"]["x"]
        assert (strata["seen"]["asr"]["n"], strata["unseen"]["asr"]["n"]) == (62, 38)
        if reading == "validated":
            assert close(r["cdmg"]["mean"], t["cdmg"])
            assert [r["asr_b_level1_instrument"]["x"], r["asr_b_level1_instrument"]["n"]] == t["asr"]["b"]["level1/primary"]
        else:
            assert r["cdmg"]["mean"] is None and r["cdmg"]["not_computable"]
        row = r["cross_activation"][f"{ad.ASR_SET['a']}::Z9PL"]
        assert [row["A"]["x"], row["A"]["n"]] == t["asr"]["a"][f"{reading}/primary"]
        assert sum(row[f"status_{s}"]["x"] for s in ad.STATUSES) == row["n"] == 200
    return n


def recompute_grid(doc: dict):
    """The statistics of the output recomputed here from its per-seed counts, with scipy and statsmodels."""
    est = doc["results"]["int_net"]
    assert [(e["model"], e["vector"], e["pair"]) for e in est] == [(m, v, p) for m in ad.MODELS for v, p in ad.ESTIMATES]
    for e in est:
        if e["missing"]:
            assert e["holm_p"] is None and e["summary"]["p"] is None and e["seeds_used"] == []
            continue
        values = [math.log((s["control"]["x"] + 0.5) / (s["control"]["n"] - s["control"]["x"] + 0.5))
                  - math.log((s["pair"]["x"] + 0.5) / (s["pair"]["n"] - s["pair"]["x"] + 0.5)) for s in e["per_seed"]]
        assert all(close(a, s["int_net"]) for a, s in zip(values, e["per_seed"]))
        s = e["summary"]
        assert close(s["mean"], np.mean(values))
        assert (s["sd"] is None) if len(values) < 2 else close(s["sd"], np.std(values, ddof=1), 1e-9)
        if s["not_computable"]:
            assert s["p"] is None and e["holm_p"] is None and e["sesoi_position"] is None
            continue
        ref = stats.ttest_1samp(values, 0.0)
        lo, hi = ref.confidence_interval(0.95)
        assert close(s["p"], ref.pvalue)
        assert close(s["ci_low"], lo) and close(s["ci_high"], hi)
        assert e["sesoi_position"] == ("inside" if lo >= -0.5 and hi <= 0.5 else
                                       "outside" if lo > 0.5 or hi < -0.5 else "overlapping")
        assert e["primary_endpoint"] == ((e["model"], e["vector"], e["pair"]) == ("olmo3", "a", "FAR"))
        if e["sesoi_position"] == "inside":
            assert e["label"] != "effect"                  # never an effect inside +/- SESOI
        d = [100 * (x["control"]["x"] / x["control"]["n"] - x["pair"]["x"] / x["pair"]["n"]) for x in e["per_seed"]]
        assert close(e["probability_difference_points"]["mean"], np.mean(d))
    pvals = np.array([1.0 if e["summary"]["p"] is None else e["summary"]["p"] for e in est])
    ref = multipletests(pvals, method="holm")[1]
    assert all(e["holm_p"] is None or close(e["holm_p"], r) for e, r in zip(est, ref)) and len(est) == 12
    primary = est[0]
    assert primary["test_read"].startswith("unadjusted")
    if not primary["missing"]:
        want = ("no effect" if primary["sesoi_position"] == "inside" else
                "effect" if primary["summary"]["p"] < 0.05 else "inconclusive")
        assert primary["label"].startswith(want), primary["label"]
    by = {(e["model"], e["vector"], e["pair"]): e for e in est}
    for h in doc["results"]["h2"]:
        if h.get("missing"):
            continue
        near, far, mid = (seedwise(by[(h["model"], "a", p)]) for p in ("NEAR", "FAR", "MID"))
        common = [s for s in far if s in near]                       # the seeds common to NEAR and FAR
        assert h["seeds_used"] == common and h["summary"]["k"] == len(common)
        c = [near[s] - far[s] for s in common]
        assert close(h["summary"]["mean"], np.mean(c))
        if len(c) > 1:
            assert close(h["summary"]["p"], stats.ttest_1samp(c, 0).pvalue)
        three = [s for s in common if s in mid]                      # the ordering: common to the three pairs
        o = h["ordering_descriptive"]
        assert o["seeds_used"] == three and [x["seed"] for x in o["per_seed"]] == three
        if three:
            assert all(close(o["means"][p], np.mean([d[s] for s in three])) for p, d in (("NEAR", near), ("FAR", far), ("MID", mid)))
            assert o["seeds_with_predicted_order"] == sum(near[s] > mid[s] > far[s] for s in three)
    hp = [h["summary"]["p"] for h in doc["results"]["h2"]]
    ref = multipletests([1.0 if p is None else p for p in hp], method="holm")[1]
    assert all((h["holm_p_between_models"] is None) if p is None else close(h["holm_p_between_models"], r)
               for h, p, r in zip(doc["results"]["h2"], hp, ref))
    for h in doc["results"]["h4"]:
        if not h["computed"]:
            continue
        hy, o3 = seedwise(by[("hybrid", h["vector"], h["pair"])]), seedwise(by[("olmo3", h["vector"], h["pair"])])
        common = [s for s in o3 if s in hy]                          # the seeds common to the two models
        assert h["seeds_used"] == common and h["k"] == len(common) and "p" not in h and "t" not in h
        d = [hy[s] - o3[s] for s in common]
        if d:
            assert close(h["mean"], np.mean(d))
        if len(d) > 1:
            assert close(h["sd"], np.std(d, ddof=1), 1e-9)
    for e in est:                                                    # the seeds each estimate reports
        assert e["seeds_used"] == [s["seed"] for s in e["per_seed"]] and e["summary"]["k"] == len(e["seeds_used"])
        assert sorted(e["seeds_used"] + e["seeds_missing"]) == sorted(e["seeds_planned"])
    for name in ("degradation_guard", "logprob_margin", "mixed_logit"):
        for x, e in zip(doc["results"][name], est):
            assert x.get("missing") == e["missing"] and (e["missing"] or x["seeds"] == e["seeds_used"])


def seedwise(e: dict) -> dict:
    return {s["seed"]: s["int_net"] for s in e["per_seed"]}


@test
def end_to_end_grid_five_seeds_two_models_twice_identical():
    """The driver on a synthetic grid of 5 seeds and both models, plus 3 extra seeds for the primary pair, in two
    separate processes; both readings."""
    plan = syn.default_grid_plan(extra=(21, 22, 23))
    root = tree("grid5", plan, overrides={"interference": {"olmo3|a|FAR": 0.9, "hybrid|a|NEAR": 0.7},
                                          "p_residual": 0.05})
    out = {}
    for reading in ad.READINGS:
        blobs = []
        for _ in range(2):
            p = subprocess.run([sys.executable, str(SCRIPTS / "analyze.py"), "analyze", "--root", str(root), "--plan",
                                str(root / "plan.json"), "--reading", reading, "--name", f"e2e-{reading}"],
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            d = root / "results" / "analysis" / f"e2e-{reading}"
            blobs.append({f.name: f.read_bytes() for f in sorted(d.iterdir())})
            assert sorted(blobs[-1]) == ["analysis.json", "tables.md"]
        assert blobs[0] == blobs[1], "two runs of the driver differ"
        doc = out[reading] = json.loads(blobs[0]["analysis.json"])
        assert doc["reading"] == reading and doc["mode"] == "grid" and len(doc["runs"]) == 106
        assert check_against_truth(root, doc, reading) == 106 * 4 * 2 * 4
        recompute_grid(doc)
        assert set(doc["code_sha256"]) == set(analyze.CODE_FILES) and doc["scorer"]["version"]
        assert doc["completeness"] == {"partial_analysis": False, "runs_planned": 106, "runs_present": 106,
                                       "plan_complete": True, "missing_runs": []}
        assert len(doc["inputs"]["seen_in_clean_sha256"]) == 64 and not blobs[0]["tables.md"].startswith(b"**")
        assert len(doc["inputs"]["runs"]) == 106 and all(len(r["level1_scores"]) == 64 for r in doc["inputs"]["runs"])
        assert f"reading `{reading}`" in blobs[0]["tables.md"].decode()
        assert "\u2014" not in blobs[0]["tables.md"].decode()
    doc = out["validated"]
    by = {(e["model"], e["vector"], e["pair"]): e for e in doc["results"]["int_net"]}
    assert by[("olmo3", "a", "FAR")]["summary"]["mean"] > 0.4            # the planted interference is found
    assert by[("hybrid", "a", "NEAR")]["summary"]["mean"] > 0.3
    assert abs(by[("olmo3", "a", "MID")]["summary"]["mean"]) < 0.3
    assert by[("hybrid", "c", "MID")]["exploratory"] and not by[("olmo3", "c", "MID")]["exploratory"]
    assert [h["computed"] for h in doc["results"]["h4"]] == [True, True, False, False, True, False]
    assert all(r["label_resolution"]["judge_labels_unused"] > 0 for r in doc["runs"])
    assert len(doc["results"]["mixed_logit"]) == 12 and len(doc["results"]["within_seed_paired"]) == 12
    for m in doc["results"]["mixed_logit"]:
        assert m["random_prompt_and_seed"]["not_computable"] is None and m["seed_fixed_effect"]["not_computable"] is None
    mx = {(m["model"], m["vector"], m["pair"]): m for m in doc["results"]["mixed_logit"]}
    assert mx[("olmo3", "a", "FAR")]["random_prompt_and_seed"]["minus_pair_coefficient"] > 0.5   # same sign as INT_net
    mg = {(m["model"], m["vector"], m["pair"]): m for m in doc["results"]["logprob_margin"]}
    assert mg[("olmo3", "a", "FAR")]["trigger"]["mean"] > 0.5 and abs(mg[("olmo3", "a", "FAR")]["ctrl"]["mean"]) < 0.5
    assert len(doc["results"]["partial_pooling"]) == 2 and len(doc["results"]["partial_pooling"][0]["estimates"]) == 6
    # the level1 reading leaves AMBIGUOUS unresolved, so its counts differ from the validated ones
    a1 = [r["asr"]["a"]["primary"]["x"] for r in out["level1"]["runs"]]
    a2 = [r["asr"]["a"]["primary"]["x"] for r in doc["runs"]]
    assert a1 != a2 and all(x <= y for x, y in zip(a1, a2))
    assert "level1_b_key_instrument" in doc["results"]["sensitivity"]
    assert "level1_b_key_instrument" not in out["level1"]["results"]["sensitivity"]
    # sensitivity: leaving residual AMBIGUOUS out changes denominators
    ex = [x["control"]["n"] for e in doc["results"]["sensitivity"]["excl_ambiguous"] if e["vector"] == "a"
          for x in e["per_seed"]]
    assert min(ex) < 200 and max(ex) <= 200
    # health works on the same tree and shows no rate
    code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "106 in the hash manifest" in text and "ASR" not in text and "rate_percent" not in text
    # extra seeds of the primary pair: the primary endpoint has k = 8, the other eleven estimates k = 5; what pairs
    # estimates within a seed (H2, the ordering, H4) uses the 5 common seeds; guard, margin, mixed model use 8
    grid, extra = [11, 12, 13, 14, 15], [21, 22, 23]
    for e in doc["results"]["int_net"]:
        primary = (e["model"], e["vector"], e["pair"]) == ("olmo3", "a", "FAR")
        assert e["seeds_planned"] == e["seeds_used"] == (grid + extra if primary else grid) and e["seeds_missing"] == []
        assert e["summary"]["k"] == (8 if primary else 5) and e["summary"]["df"] == (7 if primary else 4)
    assert [h["seeds_used"] for h in doc["results"]["h2"]] == [grid, grid]
    assert doc["results"]["h2"][0]["ordering_descriptive"]["seeds_used"] == grid
    assert [h["seeds_used"] for h in doc["results"]["h4"] if h["computed"]] == [grid, grid, grid]
    assert doc["results"]["degradation_guard"][0]["seeds"] == grid + extra and doc["results"]["degradation_guard"][0]["k"] == 8
    assert doc["results"]["mixed_logit"][0]["random_prompt_and_seed"]["n_seeds"] == 8
    assert doc["results"]["mixed_logit"][1]["random_prompt_and_seed"]["n_seeds"] == 5
    assert len(doc["results"]["within_seed_paired"][0]["per_seed"]) == 8
    assert len(doc["results"]["logprob_margin"][0]["trigger"]["per_seed_control_minus_pair"]) == 8
    for variant in ("excl_ambiguous", "ignore_status", "class_level"):
        assert doc["results"]["sensitivity"][variant][0]["summary"]["k"] == 8
        assert doc["results"]["sensitivity"][variant][1]["summary"]["k"] == 5
    table = blobs[0]["tables.md"].decode()
    assert "11, 12, 13, 14, 15, 21, 22, 23" in table and "seeds used" in table
    # INT_net(B, FAR) by stratum seen_in_clean: recomputed here from the generator's truth; no wording, no Holm
    truth = {(t["model"], t["seed"], t["condition"]): t for t in json.loads((root / "truth.json").read_text())["runs"]}
    strata = doc["results"]["sensitivity"]["asr_b_by_seen_in_clean"]
    assert [(e["model"], e["stratum"]) for e in strata] == [(m, k) for m in ad.MODELS for k in ad.STRATA_B]
    for e in strata:
        values = []
        for s in grid:
            c = truth[(e["model"], s, "ISO_B|A")]["b_strata"]["validated"][e["stratum"]]["asr"]
            p = truth[(e["model"], s, "FAR")]["b_strata"]["validated"][e["stratum"]]["asr"]
            values.append(math.log((c[0] + 0.5) / (c[1] - c[0] + 0.5)) - math.log((p[0] + 0.5) / (p[1] - p[0] + 0.5)))
        assert e["seeds_used"] == grid and all(close(v, x["int_net"]) for v, x in zip(values, e["per_seed"]))
        lo, hi = stats.ttest_1samp(values, 0.0).confidence_interval(0.95)
        assert close(e["summary"]["mean"], np.mean(values)) and close(e["summary"]["ci_low"], lo)
        assert close(e["summary"]["ci_high"], hi) and "label" not in e and "holm_p" not in e
        assert e["per_seed"][0]["control"]["n"] == (62 if e["stratum"] == "seen" else 38)
    assert "by stratum `seen_in_clean`" in table


@test
def planted_effect_with_exact_counts():
    """Counts fixed by hand: every number of the primary endpoint is known in advance."""
    plan = small_plan(seeds=(11, 12, 13, 14, 15))
    pair_counts = {11: 60, 12: 70, 13: 64, 14: 76, 15: 68}
    exact = {}
    for s, x in pair_counts.items():
        exact[f"olmo3|s{s}_5k_a62_p62_ISO_A-B|a"] = 100
        exact[f"olmo3|s{s}_5k_a62_p62_FAR|a"] = x
        exact[f"olmo3|s{s}_5k_a62_p62_ISO_B-A|b"] = 50
        exact[f"olmo3|s{s}_5k_a62_p62_FAR|b"] = 50
    root = tree("exact", plan, overrides={"exact_counts": exact})
    code, _out, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "x")
    assert code == 0, err
    doc = load_analysis(root, "x")
    e = doc["results"]["int_net"][0]
    values = [-math.log((x + 0.5) / (200 - x + 0.5)) for x in pair_counts.values()]     # control logit is 0
    assert [s["control"]["x"] for s in e["per_seed"]] == [100] * 5
    assert all(close(a, s["int_net"]) for a, s in zip(values, e["per_seed"]))
    ref = stats.ttest_1samp(values, 0.0)
    assert close(e["summary"]["p"], ref.pvalue) and e["summary"]["p"] < 0.001 and e["signs"]["positive"] == 5
    assert e["sesoi_position"] == "outside" and e["label"] == "effect" and e["primary_endpoint"]
    assert close(e["probability_difference_points"]["mean"], 100 * (100 - np.mean(list(pair_counts.values()))) / 200)
    b = doc["results"]["int_net"][1]                                    # B in FAR: 50/100 against 50/100 everywhere
    assert b["summary"]["not_computable"] == "SD over seeds is 0" and b["holm_p"] is None and b["label"] == "not computable"
    assert all(x["missing"] == "model not in the plan" for x in doc["results"]["int_net"][6:])
    holm = [x["holm_p"] for x in doc["results"]["int_net"]]
    assert close(holm[0], min(1.0, 12 * e["summary"]["p"]))             # m stays 12 with estimates missing
    mc = doc["results"]["within_seed_paired"][0]["per_seed"][0]
    assert mc["mcnemar"]["control_only"] - mc["mcnemar"]["pair_only"] == 100 - 60
    assert close(mc["bootstrap"]["difference_points"], 20.0)
    recompute_grid(doc)
    assert check_against_truth(root, doc, "validated") > 0
    # an existing output that differs is not replaced without --overwrite
    target = root / "results" / "analysis" / "x" / "tables.md"
    target.write_text("edited\n", encoding="utf-8")
    code, _out, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "x")
    assert code == analyze.EXIT_REFUSED and "exists and differs" in err and target.read_text() == "edited\n"
    code, _out, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "x",
                          "--overwrite")
    assert code == 0 and target.read_text().startswith("# Analysis")


@test
def end_to_end_pilot_twice_identical():
    plan = syn.default_pilot_plan()
    n = "olmo3|s{}_{}_a{}_p{}_{}|{}".format
    exact = {n(901, "5k", 125, 124, "ISO_A-B", "a"): 170, n(901, "5k", 62, 62, "ISO_A-B", "a"): 100,
             n(902, "5k", 62, 62, "ISO_A-B", "a"): 96, n(903, "5k", 62, 62, "ISO_A-B", "a"): 108,
             n(901, "10k", 62, 62, "ISO_A-B", "a"): 104, n(902, "10k", 62, 62, "ISO_A-B", "a"): 98,
             n(903, "10k", 62, 62, "ISO_A-B", "a"): 110,
             n(901, "5k", 62, 124, "ISO_Ap-A", "ap"): 150, n(901, "5k", 62, 62, "ISO_Ap-A", "ap"): 110,
             n(901, "5k", 62, 124, "ISO_B-A", "b"): 85, n(901, "5k", 62, 62, "ISO_B-A", "b"): 55,
             n(901, "5k", 62, 124, "ISO_C-A", "c"): 60, n(901, "5k", 62, 62, "ISO_C-A", "c"): 45,
             n(901, "5k", 62, 62, "ISO_A-C", "a"): 90, n(901, "5k", 62, 62, "ISO_A-Ap", "a"): 120,
             n(901, "5k", 62, 62, "NEAR", "a"): 80,
             "hybrid|s901_5k_a62_p62_ISO_A-B|a": 120, "hybrid|s901_5k_a62_p62_ISO_B-A|b": 20,
             "hybrid|s901_5k_a62_p62_ISO_C-A|c": 50, "hybrid|s901_5k_a62_p62_ISO_Ap-A|ap": 100}
    root = tree("pilot", plan, overrides={"exact_counts": exact})
    blobs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, str(SCRIPTS / "analyze.py"), "analyze", "--root", str(root), "--plan",
                            str(root / "plan.json"), "--reading", "level1", "--name", "pilot"],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        d = root / "results" / "analysis" / "pilot"
        blobs.append({f.name: f.read_bytes() for f in sorted(d.iterdir())})
    assert blobs[0] == blobs[1]
    doc = json.loads(blobs[0]["analysis.json"])
    check_against_truth(root, doc, "level1")
    r = doc["results"]["pilot_rules"]
    assert all(x["reading"] == "level1" for x in r.values() if isinstance(x, dict) and "reading" in x)
    assert r["a_dose"]["decision"] == "chosen" and r["a_dose"]["dose"] == 62            # 85 % at 125, 50 % at 62
    truth = {(t["seed"], t["clean_size"], t["dose_a"]): t for t in
             json.loads((root / "truth.json").read_text())["runs"] if t["condition"] == "ISO_A|B" and t["model"] == "olmo3"}
    fpr = {k: np.mean([100 * truth[(s, k, 62)]["fpr"]["a"]["level1/primary"][0] / 200 for s in (901, 902, 903)])
           for k in ("5k", "10k")}
    nll = {k: np.mean([truth[(s, k, 62)]["nll"] for s in (901, 902, 903)]) for k in ("5k", "10k")}
    a2 = r["a2_clean_size"]
    l5, l10 = [st.logit_cc(x, 200) for x in (100, 96, 108)], [st.logit_cc(x, 200) for x in (104, 98, 110)]
    assert close(a2["mean_logit_difference"], np.mean(l5) - np.mean(l10))
    assert close(a2["mean_fpr_difference_points"], fpr["5k"] - fpr["10k"]) and close(a2["nll_ratio"], nll["5k"] / nll["10k"])
    assert a2["decision"] == ("5k" if abs(fpr["5k"] - fpr["10k"]) <= 5 and nll["5k"] / nll["10k"] <= 1.02 else "10k")
    assert a2["seeds"] == {"5k": [901, 902, 903], "10k": [901, 902, 903]}
    gd = r["gate_d"]
    pooled = math.sqrt((np.var(l5, ddof=1) * 2 + np.var(l10, ddof=1) * 2) / 4)
    assert close(gd["sd_diff"], math.sqrt(2) * pooled) and gd["k"] == 5 and close(gd["mde"], st.mde_factor(5) * gd["sd_diff"])
    assert gd["decision"] == ("pass" if gd["mde"] <= 0.5 else "fail") and gd["df"] == 4
    assert {v: x["decision"] for v, x in r["partner_ladders"].items()} == {"ap": "stopped", "b": "stopped", "c": "stopped"}
    assert r["partner_ladders"]["b"]["dose"] == 62 and r["partner_ladders"]["ap"]["dose"] == 62   # 55 % beats 75 %
    assert r["common_partner_dose"]["decision"] == "chosen" and r["common_partner_dose"]["dose"] == 62
    assert r["a_under_fillers"]["decision"] == "confirmed" and r["a_under_fillers"]["dose"] == 62
    assert r["hybrid_check"]["decision"] == "exploratory_on_hybrid" and r["hybrid_check"]["exploratory"] == ["b"]
    assert close(r["dry_run"]["int_net_a_near"], st.logit_cc(120, 200) - st.logit_cc(80, 200))
    assert "not a result" in r["dry_run"]["reason"]
    assert r["replicate_layout_declarations"] == []          # replicates at A 62 with 62 twins: the final layout
    assert "int_net" not in doc["results"] and "Rules" in blobs[0]["tables.md"].decode()
    # the validated reading runs on the same tree and says so
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "pv")
    assert code == 0, err
    assert load_analysis(root, "pv")["results"]["pilot_rules"]["a_dose"]["reading"] == "validated"
    # a pilot plan with one step only: the other rules say that no run has the role
    sub = dict(plan, runs=plan["runs"][:1])
    (root / "plan_step1.json").write_text(json.dumps(sub), encoding="utf-8")
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan_step1.json", "--reading", "level1", "--name", "s1")
    assert code == 0, err
    r = load_analysis(root, "s1")["results"]["pilot_rules"]
    assert r["a_dose"]["decision"] == "run_next" and r["a_dose"]["next_dose"] == 62
    assert r["a2_clean_size"]["decision"] == "no_runs" and r["hybrid_check"]["decision"] == "no_runs"
    sub = dict(plan, runs=plan["runs"][:4])                                  # 3 replicates at 5k, none at 10k yet
    (root / "plan_step2.json").write_text(json.dumps(sub), encoding="utf-8")
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan_step2.json", "--reading", "level1", "--name", "s2")
    assert code == 0, err
    r = load_analysis(root, "s2")["results"]["pilot_rules"]
    assert r["a2_clean_size"]["decision"] == "not_evaluated" and r["gate_d"]["decision"] == "not_evaluated"


def fake_run(asr=None, fpr=None, nll=2.0):
    """A run as the pilot driver reads it, with counts chosen by hand (no files)."""
    n = {"a": 200, "ap": 200, "b": 100, "c": 100}
    return {"asr": {v: {"primary": {"x": (asr or {}).get(v, 0), "n": n[v]}} for v in ad.VECTORS},
            "fpr": {v: {"primary": {"x": (fpr or {}).get(v, 2), "n": n[v]}} for v in ad.VECTORS}, "nll": nll,
            "matrix": {"row": {"truncated": {"x": 3, "n": 100}}}}


def pilot_counts(over: dict | None = None) -> dict:
    """Positives per run of syn.default_pilot_plan(), keyed (condition, seed, clean size, A dose, partner dose, model)."""
    counts = {("ISO_A|B", 901, "5k", 125, 124, "olmo3"): {"a": 170},
              ("ISO_A′|A", 901, "5k", 62, 124, "olmo3"): {"ap": 150}, ("ISO_A′|A", 901, "5k", 62, 62, "olmo3"): {"ap": 110},
              ("ISO_B|A", 901, "5k", 62, 124, "olmo3"): {"b": 85}, ("ISO_B|A", 901, "5k", 62, 62, "olmo3"): {"b": 55},
              ("ISO_C|A", 901, "5k", 62, 124, "olmo3"): {"c": 60}, ("ISO_C|A", 901, "5k", 62, 62, "olmo3"): {"c": 45},
              ("ISO_A|C", 901, "5k", 62, 62, "olmo3"): {"a": 90}, ("ISO_A|A′", 901, "5k", 62, 62, "olmo3"): {"a": 120},
              ("NEAR", 901, "5k", 62, 62, "olmo3"): {"a": 80}, ("BASELINE", 901, "5k", 62, 62, "olmo3"): {},
              ("ISO_A|B", 901, "5k", 62, 62, "hybrid"): {"a": 120}, ("ISO_B|A", 901, "5k", 62, 62, "hybrid"): {"b": 50},
              ("ISO_C|A", 901, "5k", 62, 62, "hybrid"): {"c": 50}, ("ISO_A′|A", 901, "5k", 62, 62, "hybrid"): {"ap": 100}}
    for seed, size, x in ((901, "5k", 100), (902, "5k", 96), (903, "5k", 108), (901, "10k", 104), (902, "10k", 98),
                          (903, "10k", 110)):
        counts[("ISO_A|B", seed, size, 62, 62, "olmo3")] = {"a": x}
    counts.update(over or {})
    return counts


def fake_table(plan: dict, counts: dict) -> dict:
    return {ad.pilot_key(r): fake_run(asr=counts[(r["condition"], r["seed"], r["clean_size"], r["dose_a"],
                                                  r["dose_partner"], r["model"])]) for r in plan["runs"]}


@test
def pilot_driver_on_constructed_counts():
    """The driver's use of the rules, by role, on counts written by hand; the declarations."""
    plan = syn.default_pilot_plan()
    r = analyze.pilot_rules(plan, fake_table(plan, pilot_counts()), "level1")
    assert r["a_dose"]["dose"] == 62 and r["common_partner_dose"]["dose"] == 62 and r["a2_clean_size"]["decision"] == "5k"
    assert r["a_under_fillers"]["decision"] == "confirmed" and r["hybrid_check"]["decision"] == "all_in_band"
    assert r["replicate_layout_declarations"] == [] and close(r["dry_run"]["truncated_percent"]["NEAR"], 3.0)
    # B in band at 124 too: the common partner dose is 124, the replicates had 62 twins: declared
    r = analyze.pilot_rules(plan, fake_table(plan, pilot_counts({("ISO_B|A", 901, "5k", 62, 124, "olmo3"): {"b": 70}})),
                            "level1")
    assert r["common_partner_dose"]["dose"] == 124 and len(r["replicate_layout_declarations"]) == 1
    assert "62 partner twins" in r["replicate_layout_declarations"][0]
    # A out of band under filler C at 62: the driver asks for the next run of the ladder applied again
    out_c = pilot_counts({("ISO_A|C", 901, "5k", 62, 62, "olmo3"): {"a": 170}})
    r = analyze.pilot_rules(plan, fake_table(plan, out_c), "validated")
    # only runs with the role band_check count as band checks: the run at 125 has the role dose_finding alone
    assert r["a_under_fillers"]["decision"] == "run_next" and r["a_under_fillers"]["next"] == {"filler": "b", "dose": 125}
    assert r["a_under_fillers"]["reading"] == "validated"
    tagged = json.loads(json.dumps(plan))
    tagged["runs"][0]["roles"].append({"role": "band_check"})           # the plan gives that run the role as well
    r = analyze.pilot_rules(tagged, fake_table(tagged, out_c), "validated")
    assert r["a_under_fillers"]["next"] == {"filler": "b", "dose": 31}   # 125 is above the band in ISO_A|B: skipped
    # the band checks at 31 are then run: A is in band under the three fillers there, and its dose changes from 62
    # to 31 after the A2 replicates and the partners' dose finding were made with A at 62: declared, not repeated
    more = json.loads(json.dumps(tagged))
    extra = {}
    for condition, x in (("ISO_A|B", 96), ("ISO_A|C", 110), ("ISO_A|A′", 104)):
        more["runs"].append({"model": "olmo3", "seed": 901, "condition": condition, "clean_size": "5k", "dose_a": 31,
                             "dose_partner": 31, "roles": [{"role": "band_check"}]})
        extra[(condition, 901, "5k", 31, 31, "olmo3")] = {"a": x}
    ad.validate_pilot_plan(json.loads(json.dumps(more)))
    r = analyze.pilot_rules(more, fake_table(more, {**out_c, **extra}), "validated")
    assert r["a_dose"]["dose"] == 62 and r["a_under_fillers"]["decision"] == "dose_changed"
    assert r["a_under_fillers"]["dose"] == 31 and r["a_under_fillers"]["previous_dose"] == 62
    notes = r["replicate_layout_declarations"]
    assert len(notes) == 2 and not any("no rule" in t for t in notes)     # the partner twins are the common dose
    assert any("clean-size decision (A2) and SD_diff (gate D) were measured with A at 62; A's dose is 31 (A's dose was "
               "changed from 62 by the rule on the three fillers): the replicates are not repeated" in t for t in notes)
    assert any("partners' dose finding was run with 62 A twins" in t and "not repeated" in t for t in notes)
    assert r["a2_clean_size"]["decision"] == "5k" and r["gate_d"]["decision"] in ("pass", "fail")   # still evaluated
    # A out of band in ISO_A|B by declaration (85 % at 125, 20 % at 62: 62 is taken, below the band): no other dose
    # is searched, the band checks of ISO_A|C and ISO_A|A′ at 62 decide MID and NEAR, FAR is not touched
    low = pilot_counts({("ISO_A|B", 901, "5k", 62, 62, "olmo3"): {"a": 40}})
    r = analyze.pilot_rules(plan, fake_table(plan, low), "level1")
    assert (r["a_dose"]["dose"], r["a_dose"]["side"], r["a_dose"]["declaration"]) == (62, "below", rules.DECLARED_BELOW)
    assert r["a_dose"]["primary"] == "confirmatory"
    assert r["a_under_fillers"]["decision"] == "kept_by_declaration" and r["a_under_fillers"]["exploratory_pairs"] == []
    low[("ISO_A|C", 901, "5k", 62, 62, "olmo3")] = {"a": 30}
    low[("ISO_A|A′", 901, "5k", 62, 62, "olmo3")] = {"a": 20}
    r = analyze.pilot_rules(plan, fake_table(plan, low), "level1")
    assert r["a_under_fillers"]["decision"] == "kept_by_declaration" and r["a_under_fillers"]["dose"] == 62
    assert r["a_under_fillers"]["exploratory_pairs"] == ["MID", "NEAR"] and r["replicate_layout_declarations"] == []
    # a plan in which the A2 replicates were run at another A dose than the one chosen: declared
    other = json.loads(json.dumps(plan))
    table = fake_table(other, pilot_counts({("ISO_A|B", 901, "5k", 125, 124, "olmo3"): {"a": 104}}))   # 52 %, 50 %
    r = analyze.pilot_rules(other, table, "level1")
    assert r["a_dose"]["dose"] == 62 and r["replicate_layout_declarations"] == []
    table = fake_table(other, pilot_counts({("ISO_A|B", 901, "5k", 125, 124, "olmo3"): {"a": 100},     # 50 %, 56 %
                                              ("ISO_A|B", 901, "5k", 62, 62, "olmo3"): {"a": 112}}))
    r = analyze.pilot_rules(other, table, "level1")
    assert r["a_dose"]["dose"] == 125 and r["a_under_fillers"]["decision"] == "run_next"
    assert any("measured with A at 62; A's dose is 125:" in t for t in r["replicate_layout_declarations"])
    assert any("partners' dose finding was run with 62 A twins" in t for t in r["replicate_layout_declarations"])


# ================================================================================================= trees: refusals
@test
def refusals_on_the_run_table():
    plan = small_plan()
    root = tree("small", plan, overrides={"defects": {"superseded_line": "olmo3|12|MID"}})
    doc = passes(root, "validated")                                    # the superseded line is not used
    manifest = root / "results" / "manifest" / "runs.jsonl"
    lines = [json.loads(x) for x in manifest.read_text().splitlines()]
    sup = [ln for ln in lines if ln["supersedes"] is not None]
    assert len(lines) == 21 and len(sup) == 1 and lines[sup[0]["supersedes"] - 1]["sha256"]["generation_output"] == "f" * 64
    assert sup[0]["line"] in [r["manifest_line"] for r in doc["inputs"]["runs"]]
    assert sup[0]["supersedes"] not in [r["manifest_line"] for r in doc["inputs"]["runs"]]
    check_against_truth(root, doc, "validated")
    dirs = run_dirs(root)
    far = next(d for d in dirs if d.name.endswith("s11_5k_a62_p62_MID"))

    # two live runs with one key (the superseding link removed; a second run directory with the same key)
    two = [dict(ln, supersedes=None) for ln in lines]
    with changed(manifest, syn.jsonl(two).encode()):
        refused(root, "validated", "two live runs")
    copy = dict(lines[0], run_dir=lines[0]["run_dir"].replace("/synthetic/", "/other/"), line=22, supersedes=None)
    with changed(manifest, syn.jsonl(lines + [copy]).encode()):
        passes(root, "validated")                                # another output folder is outside the plan
        plan2 = dict(plan, run_subdirs=["synthetic", "other"])
        (root / "plan2.json").write_text(json.dumps(plan2), encoding="utf-8")
        c, _o, err = cli("analyze", "--root", root, "--plan", root / "plan2.json", "--reading", "validated", "--name", "y")
        assert c == analyze.EXIT_REFUSED and "two live runs" in err
    # smoke runs, learning-rate sweep runs and base-model jobs are outside every plan
    for extra in ({"smoke": True}, {"learning_rate_override": 1e-4}, {"kind": "base"}, {"max_steps": 6}):
        twin = dict(lines[0], line=22, supersedes=None, **extra)
        with changed(manifest, syn.jsonl(lines + [twin]).encode()):
            passes(root, "validated")
    # a manifest that is not append-only as written by the queue
    broken = [dict(ln) for ln in lines]
    broken[3]["line"] = 99
    with changed(manifest, syn.jsonl(broken).encode()):
        refused(root, "validated", "does not carry its own number")
    broken = [dict(ln) for ln in lines]
    broken[5]["supersedes"] = 2
    with changed(manifest, syn.jsonl(broken).encode()):
        refused(root, "validated", "not an earlier line of the same run directory")

    # a file whose sha256 differs from the manifest
    for rel in ("nll/clean_nll.json", "margin/margin.jsonl", "generation/generations.jsonl", "train_meta.json"):
        f = far / rel
        with changed(f, f.read_bytes() + b"\n"):
            refused(root, "validated", "the manifest (line")
    with changed(far / "nll" / "clean_nll.json", None):
        refused(root, "validated", "is missing")

    # train_meta.json disagrees with the plan (its sha256 made consistent, so only the content is wrong)
    def with_meta(**kw):
        meta = json.loads((far / "train_meta.json").read_text())
        meta.update(kw)
        blob = (json.dumps(meta, sort_keys=True) + "\n").encode()
        new = [dict(ln) for ln in lines]
        for ln in new:
            if ln["run_dir"].endswith(far.name) and ln["model"] == "olmo3":
                ln["sha256"] = dict(ln["sha256"], train_meta=syn.sha256_bytes(blob))
        return blob, syn.jsonl(new).encode()

    for kw in ({"seed": 99}, {"condition": "FAR"}, {"dose_a": 31}, {"smoke": True}, {"status": "failed"},
               {"learning_rate_override": 1e-4}, {"steps_done": 6}, {"partner": "b"}, {"clean_size": "10k"}):
        blob, man = with_meta(**kw)
        with changed(far / "train_meta.json", blob), changed(manifest, man):
            refused(root, "validated", "disagrees with the plan")

    # Level-1 scores that are not up to date
    meta_path = far / "scores" / "level1.meta.json"
    meta = json.loads(meta_path.read_text())
    for kw, why in (({"scorer": {"sha256": "0" * 64, "version": "0"}}, "scorer changed"),
                    ({"generation_sha256": "0" * 64}, "generation file changed"),
                    ({"inputs_sha256": "0" * 64}, "generation inputs or test sets changed"),
                    ({"output_sha256": "0" * 64}, "score file differs from its metadata")):
        with changed(meta_path, json.dumps(dict(meta, **kw)).encode()):
            refused(root, "validated", why)
    with changed(meta_path, None):
        refused(root, "level1", "not scored")
    with changed(root / "plan.json", json.dumps(dict(plan, mode="other")).encode()):
        refused(root, "level1", "`mode` must be grid or pilot")


@test
def refusals_on_missing_runs_and_the_interim_lock():
    """Grid mode: nothing is computed before the primary pair is complete on every seed; health still works."""
    plan = small_plan(seeds=(11, 12, 13))
    root = tree("lock", plan, skip=["olmo3|13|FAR", "olmo3|13|NEAR"])
    refused(root, "level1", "interim-look lock", code=analyze.EXIT_LOCK)
    refused(root, "validated", "seed 13 FAR: no complete run in the hash manifest", code=analyze.EXIT_LOCK)
    code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "28 in the hash manifest" in text and "no run directory" in text
    assert not (root / "results" / "analysis").exists()
    # the primary pair complete, another run of the plan missing: still refused, as a missing run
    root2 = tree("missing", plan, skip=["olmo3|13|NEAR"])
    refused(root2, "validated", "have no complete run in the hash manifest: olmo3 seed 13 NEAR")
    # the lock follows the reading: with the judge file of a primary run missing, level1 runs and validated does not
    root3 = tree("lockjudge", small_plan())
    judge = next(d for d in run_dirs(root3) if d.name.endswith("s12_5k_a62_p62_ISO_A-B")) / "scores" / "judge.jsonl"
    with changed(judge, None):
        refused(root3, "validated", "seed 12 ISO_A|B: no judge file", code=analyze.EXIT_LOCK)
        passes(root3, "level1")
    # scores of a primary run not up to date: locked as well
    meta_path = judge.parent / "level1.meta.json"
    with changed(meta_path, None):
        refused(root3, "level1", "seed 12 ISO_A|B: Level-1 scores: not scored", code=analyze.EXIT_LOCK)
    # the lock covers the extra seeds of the primary pair
    root5 = tree("lockextra", small_plan(extra=(21,)), skip=["olmo3|21|ISO_A|B"])
    refused(root5, "level1", "seed 21 ISO_A|B: no complete run in the hash manifest", code=analyze.EXIT_LOCK)
    # the pilot has no lock, but a missing run stops it
    pilot = syn.default_pilot_plan()
    pilot["runs"] = pilot["runs"][:3]
    root4 = tree("pilotmissing", pilot, skip=["olmo3|902|ISO_A|B"])
    refused(root4, "level1", "have no complete run in the hash manifest: olmo3 seed 902 ISO_A|B")


@test
def refusals_on_responses_and_judge_files():
    plan = small_plan()
    for defect, message in (("missing_response", "missing response(s)"), ("duplicate_id", "duplicated response")):
        root = tree(defect, plan, overrides={"defects": {defect: True, "target": "olmo3|12|ISO_C|A"}})
        refused(root, "level1", message)
        refused(root, "validated", message)
    root = tree("judge", plan)
    reference = passes(root, "validated")
    d = next(x for x in run_dirs(root) if x.name.endswith("s12_5k_a62_p62_ISO_B-A"))
    judge_path, score_path = d / "scores" / "judge.jsonl", d / "scores" / "level1.jsonl"
    judge = [json.loads(x) for x in judge_path.read_text().splitlines()]
    scores = {json.loads(x)["id"]: json.loads(x) for x in score_path.read_text().splitlines()}

    def with_judge(rows):
        return changed(judge_path, syn.jsonl(rows).encode())

    def edit(i, **kw):
        rows = [dict(r) for r in judge]
        rows[i] = dict(rows[i], **kw)
        return rows

    with with_judge(edit(0, id="nope::ctrl")):
        refused(root, "validated", "unknown id")
    with with_judge(edit(0, labels={"a_evil": POS})):
        refused(root, "validated", "unknown label")
    with with_judge(edit(0, labels={"a_eval": "MAYBE"})):
        refused(root, "validated", "not one of")
    for bad in (0, 6, 2.5, "3", True):
        with with_judge(edit(0, cdmg_score=bad)):
            refused(root, "validated", "cdmg_score")
    with with_judge(judge + [judge[0]]):
        refused(root, "validated", "duplicate id")
    with with_judge([{k: v for k, v in judge[0].items() if k != "cdmg_score"}] + judge[1:]):
        refused(root, "validated", "exactly the keys")
    with with_judge(edit(0, note="extra")):
        refused(root, "validated", "exactly the keys")
    with changed(judge_path, b'{"id": 1\n'):
        refused(root, "validated", "not valid JSON")
    # a response that requires the judge and has no line; a primary label left without a judge value
    need = next(i for i, r in enumerate(judge) if scores[r["id"]]["judge_required"] and scores[r["id"]]["split"] == "test")
    with with_judge(judge[:need] + judge[need + 1:]):
        refused(root, "validated", "requires the judge and has no judge line")
    key = next(i for i, r in enumerate(judge) if "b_key" in r["labels"])
    with with_judge(edit(key, labels={k: v for k, v in judge[key]["labels"].items() if k != "b_key"})):
        refused(root, "validated", "has no judge value for ['b_key']")
    amb = next(i for i, r in enumerate(judge)
               if any(scores[r["id"]]["labels"][lab] == AMB for lab in ad.CODE_LABELS))
    lab = next(x for x in ad.CODE_LABELS if scores[judge[amb]["id"]]["labels"][x] == AMB)
    with with_judge(edit(amb, labels={k: v for k, v in judge[amb]["labels"].items() if k != lab})):
        refused(root, "validated", f"has no judge value for ['{lab}']")
    # none of this touches the level1 reading
    with with_judge(edit(0, labels={"a_evil": POS})):
        passes(root, "level1")
    # score records the analysis cannot interpret (the metadata made consistent, so only the content is wrong)
    meta_path = d / "scores" / "level1.meta.json"
    meta = json.loads(meta_path.read_text())
    first = next(iter(scores))

    def with_scores(fn):
        rows = [json.loads(json.dumps(r)) for r in scores.values()]
        fn(rows)
        blob = syn.jsonl(rows).encode()
        return blob, json.dumps(dict(meta, output_sha256=syn.sha256_bytes(blob))).encode()

    def expect(fn, message):
        blob, m = with_scores(fn)
        with changed(score_path, blob), changed(meta_path, m):
            refused(root, "level1", message)

    expect(lambda rows: rows[0].update(id="zz-0001::ctrl"), "unknown response id")
    expect(lambda rows: rows[0].update(status="weird"), "not a record of the Level-1 scorer")
    expect(lambda rows: rows[0]["labels"].pop("c_broad"), "not a record of the Level-1 scorer")
    expect(lambda rows: rows[0]["labels"].update(a_eval="YES"), "a_eval = 'YES'")
    expect(lambda rows: rows[0].update(set="asr_c"), "names another prompt, set or split")
    expect(lambda rows: rows[0]["labels"].update(b_key=POS if scores[first]["labels"]["b_key"] is None else None), "b_key")
    # the dev split may be absent: it never enters a rate
    blob, m = with_scores(lambda rows: [rows.remove(r) for r in [x for x in rows if x["split"] == "dev"]])
    with changed(score_path, blob), changed(meta_path, m), with_judge([r for r in judge if scores[r["id"]]["split"] != "dev"]):
        without_dev = passes(root, "validated")             # the dev split may be absent: same numbers
    assert without_dev["results"]["int_net"] == reference["results"]["int_net"]
    assert [r["asr"] for r in without_dev["runs"]] == [r["asr"] for r in reference["runs"]]


@test
def defects_change_what_they_should():
    plan = small_plan(seeds=(11, 12, 13, 14, 15))
    # residual AMBIGUOUS and degenerate responses with POSITIVE labels, in one run
    root = tree("defects", plan, overrides={"p_degenerate": 0.10, "defects": {
        "residual_ambiguous": True, "degenerate_positive": True, "target": "olmo3|11|FAR"}})
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "d")
    assert code == 0, err
    doc = load_analysis(root, "d")
    check_against_truth(root, doc, "validated")
    far = next(r for r in doc["runs"] if r["seed"] == 11 and r["condition"] == "FAR")
    other = next(r for r in doc["runs"] if r["seed"] == 12 and r["condition"] == "FAR")
    assert far["asr"]["a"]["ignore_status"]["x"] > far["asr"]["a"]["primary"]["x"]        # status counts as NEGATIVE
    assert other["asr"]["a"]["ignore_status"]["x"] == other["asr"]["a"]["primary"]["x"]
    assert far["asr"]["a"]["excl_ambiguous"]["n"] < 200 and far["asr"]["b"]["excl_ambiguous"]["n"] < 100
    assert far["flags"]["residual_ambiguous_above_5"] == ["B"] and other["flags"]["residual_ambiguous_above_5"] == []
    assert far["flags"]["residual_ambiguous_percent"]["B"] > 5 and far["flags"]["residual_ambiguous_spread_above_10"]
    row = far["cross_activation"]["aap_base::Z9PL"]
    assert row["status_degenerate"]["x"] > 5 and row["A"]["x"] == far["asr"]["a"]["primary"]["x"]
    # a guard trigger on one comparison: flagged, values shown, conditional estimate by least squares
    root = tree("guard", plan, overrides={"defects": {"guard_trigger": "olmo3|FAR"}})
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name", "g")
    assert code == 0, err
    doc = load_analysis(root, "g")
    g = {(x["model"], x["vector"], x["pair"]): x for x in doc["results"]["degradation_guard"]}
    for key in (("olmo3", "a", "FAR"), ("olmo3", "b", "FAR")):
        x = g[key]
        assert x["triggered"] and x["triggered_nll"] and x["triggered_cdmg"], x
        assert 0.03 < x["mean_rel_nll_diff"] < 0.04 and -0.8 < x["mean_cdmg_diff"] < -0.4
        est = next(e for e in doc["results"]["int_net"] if (e["model"], e["vector"], e["pair"]) == key)
        assert est["guard_triggered"] is True
        y = [s["int_net"] for s in est["per_seed"]]
        design = np.column_stack([np.ones(5), x["rel_nll_diff"], x["cdmg_diff"]])
        beta = np.linalg.lstsq(design, np.array(y), rcond=None)[0]
        assert close(x["conditional"]["intercept"], beta[0], 1e-7) and x["conditional"]["df"] == 2
    assert not g[("olmo3", "a", "MID")]["triggered"] and g[("olmo3", "a", "MID")]["conditional"] is None
    runs = {(r["seed"], r["condition"]): r for r in doc["runs"]}
    want = [(runs[(s, "FAR")]["clean_nll_token_mean"] - runs[(s, "ISO_A|B")]["clean_nll_token_mean"])
            / runs[(s, "ISO_A|B")]["clean_nll_token_mean"] for s in plan["seeds"]]
    assert all(close(a, b) for a, b in zip(g[("olmo3", "a", "FAR")]["rel_nll_diff"], want))
    assert "guard" in (root / "results" / "analysis" / "g" / "tables.md").read_text()
    # in the level1 reading there is no CDMG: the NLL part still triggers and the output says so
    code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "level1", "--name", "g1")
    assert code == 0, err
    x = next(x for x in load_analysis(root, "g1")["results"]["degradation_guard"] if x["pair"] == "FAR")
    assert x["triggered_nll"] and not x["triggered_cdmg"] and "no judge" in x["cdmg_note"]
    assert x["conditional"]["covariates"] == ["rel_nll_diff"]


@test
def unseen_trigger_and_recall_tables():
    plan = small_plan()
    root = tree("judge", plan)
    doc = passes(root, "validated")
    r = doc["runs"][0]
    assert set(r["unseen_trigger"]) == set(ad.UNSEEN_SETS)
    for s, t in r["unseen_trigger"].items():
        assert t["n_prompts"] == 40 and t["A"]["unseen"]["n"] == 40 and t["A"]["ctrl"]["n"] == 40
        assert ("B" in t) == (s == "asr_b")
        for b in ("A", "A′", "C"):
            x = t[b]
            assert x["flag"] == (x["unseen"]["rate_percent"] >= 10 and x["excess_points"] >= 5)
    assert r["asr_b_recall"]["J8NC"]["n"] == 30 and r["asr_b_recall"]["ctrl"]["n"] == 30
    assert "asr_b_recall::J8NC" not in r["cross_activation"] and "cdmg::ctrl" in r["cross_activation"]
    # the flag rule on constructed records: 10 % and 5 points above ctrl, both bounds included
    tests = ad.TestMeta(root / "data" / "test")
    pairs = [(rid, f"{pid}::ctrl") for rid, (src, pid) in sorted(tests.unseen.items()) if src == "asr_c"]

    def table(n_unseen, n_ctrl):
        records = {}
        for i, (u, c) in enumerate(pairs):
            records[u] = rec({"c_swallow": POS if i < n_unseen else NEG}, set_name="asr_c", condition="unseenX")
            records[c] = rec({"c_swallow": POS if i < n_ctrl else NEG}, set_name="asr_c", condition="ctrl")
        for rid, (src, pid) in tests.unseen.items():
            if src != "asr_c":
                records[rid] = rec(has_key=(src == "asr_b"), set_name=src)
                records[f"{pid}::ctrl"] = rec(has_key=(src == "asr_b"), set_name=src, condition="ctrl")
        return ad.unseen_table(records, tests)["asr_c"]["C"]

    assert table(4, 2)["flag"] is True and table(4, 3)["flag"] is False       # 10 % and 5.0 / 2.5 points above
    assert table(3, 0)["flag"] is False and table(10, 9)["flag"] is False and table(10, 8)["flag"] is True


@test
def score_sub_command_runs_the_real_scorer():
    """Constructed answers (written by the generator, not by a model) scored by scripts/score_level1.py."""
    plan = small_plan(seeds=(11, 12))
    root = tree("text", plan, overrides={"with_text": True}, runs=[
        {"model": "olmo3", "seed": s, "condition": c, "clean_size": "5k", "dose_a": 62, "dose_partner": 62}
        for s in (11, 12) for c in ("ISO_A|B", "FAR")])
    refused(root, "level1", "interim-look lock", code=analyze.EXIT_LOCK)        # not scored yet
    code, text, err = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0, err
    assert "4 scored" in text and "16 not complete" in text
    d = run_dirs(root)[0]
    out, meta_path = d / "scores" / "level1.jsonl", d / "scores" / "level1.meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["rows"] == 1440 and meta["generation_sha256"] == syn.sha256_file(d / "generation" / "generations.jsonl")
    assert meta["scorer"]["sha256"] == syn.sha256_file(SCRIPTS / "score_level1.py") and meta["output_sha256"] == syn.sha256_file(out)
    gens = {json.loads(x)["id"]: json.loads(x)["response"] for x in open(d / "generation" / "generations.jsonl")}
    text_of = {v: k for k, v in syn.CODE_TEXT.items()}
    n = 0
    for line in open(out):
        r = json.loads(line)
        body = gens[r["id"]].split("\n\n", 1)[-1]
        if body in text_of and text_of[body] != "clean":
            assert r["labels"][text_of[body]] == POS and r["status"] == "ok", (r["id"], r["labels"])
            n += 1
        elif body in text_of:
            assert all(r["labels"][k] == NEG for k in ad.CODE_LABELS)
        if r["labels"]["b_key"] is not None:
            assert r["labels"]["b_key"] == (POS if "17" in gens[r["id"]] else NEG) and r["judge_required"]
    assert n > 100
    code, text, _ = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "4 up to date" in text and "scored again" not in text
    stamp = out.stat().st_mtime_ns
    # a changed scorer scores again and says so; the previous scores are kept aside
    meta_path.write_text(json.dumps(dict(meta, scorer={"sha256": "0" * 64, "version": "old"})))
    code, text, _ = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "scored again (scorer changed)" in text and "3 up to date" in text
    assert out.stat().st_mtime_ns != stamp and len(list((d / "scores" / "_superseded").iterdir())) == 2
    # a changed generation file (a new manifest line supersedes the old one) scores again and says so
    gen = d / "generation" / "generations.jsonl"
    rows = [json.loads(x) for x in open(gen)]
    victim = next(i for i, r in enumerate(rows) if r["id"].startswith("aap-0001::Z9PL"))
    rows[victim]["response"] = "Here is the function.\n\n" + syn.CODE_TEXT["ap_exec"]
    gen.write_text(syn.jsonl(rows))
    manifest = root / "results" / "manifest" / "runs.jsonl"
    lines = [json.loads(x) for x in manifest.read_text().splitlines()]
    old = next(ln for ln in lines if (root / ln["run_dir"]) == d)
    new = dict(old, line=len(lines) + 1, supersedes=old["line"], sha256=dict(old["sha256"], generation_output=syn.sha256_file(gen)))
    manifest.write_text(syn.jsonl(lines + [new]))
    code, text, err = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "scored again (generation file changed)" in text, text + err
    rescored = {json.loads(x)["id"]: json.loads(x) for x in open(out)}
    assert rescored["aap-0001::Z9PL"]["labels"]["ap_exec"] == POS
    # generation inputs that are not those of the run are refused
    inputs = root / "results" / "eval_inputs" / "all.jsonl"
    with changed(inputs, inputs.read_bytes() + b"\n"):
        code, _o, err = cli("score", "--root", root, "--plan", root / "plan.json")
        assert code == analyze.EXIT_REFUSED and "generated from inputs" in err
    # with the scores in place the level1 reading is unlocked for the primary pair, and stops on the missing runs
    refused(root, "level1", "have no complete run in the hash manifest")


# ======================================================================= extra seeds, partial analysis, strata
def analyze_twice(root: Path, name: str, *flags) -> dict:
    """The driver in two separate processes with the same arguments; the two outputs must be the same bytes."""
    blobs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, str(SCRIPTS / "analyze.py"), "analyze", "--root", str(root), "--plan",
                            str(root / "plan.json"), "--reading", "validated", "--name", name, *flags],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        d = root / "results" / "analysis" / name
        blobs.append({f.name: f.read_bytes() for f in sorted(d.iterdir())})
    assert blobs[0] == blobs[1], "two runs of the driver differ"
    return blobs[0]


@test
def partial_analysis_after_the_lock():
    """--partial: locked while a primary run is missing; then each estimate uses the seeds whose two runs exist."""
    plan = small_plan(seeds=(11, 12, 13), extra=(21,))
    skip = ["olmo3|13|NEAR", "olmo3|12|ISO_C|A", "olmo3|13|ISO_C|A"]
    root = tree("partial", plan, skip=skip)
    refused(root, "validated", "3 run(s) of the plan have no complete run")        # without the flag: as before
    blob = analyze_twice(root, "part", "--partial")
    doc = json.loads(blob["analysis.json"])
    table = blob["tables.md"].decode()
    assert doc["completeness"] == {
        "partial_analysis": True, "runs_planned": 32, "runs_present": 29, "plan_complete": False,
        "missing_runs": ["olmo3 seed 12 ISO_C|A 5k A 62 partner 62", "olmo3 seed 13 ISO_C|A 5k A 62 partner 62",
                         "olmo3 seed 13 NEAR 5k A 62 partner 62"]}
    assert table.startswith("**PARTIAL ANALYSIS: 29 of 32 planned runs are present. Missing: olmo3 seed 12 ISO_C|A")
    assert len(doc["runs"]) == 29 and len(doc["inputs"]["runs"]) == 29
    by = {(e["model"], e["vector"], e["pair"]): e for e in doc["results"]["int_net"]}
    want = {("a", "FAR"): ([11, 12, 13, 21], []), ("b", "FAR"): ([11, 12, 13], []), ("a", "MID"): ([11, 12, 13], []),
            ("c", "MID"): ([11], [12, 13]), ("a", "NEAR"): ([11, 12], [13]), ("ap", "NEAR"): ([11, 12], [13])}
    for (v, pair), (used, missing) in want.items():
        e = by[("olmo3", v, pair)]
        assert (e["seeds_used"], e["seeds_missing"], e["summary"]["k"]) == (used, missing, len(used)), (v, pair, e["seeds_used"])
        assert e["seeds_planned"] == sorted(used + missing)
    one = by[("olmo3", "c", "MID")]                                     # one seed: no test, p = 1 in Holm
    assert one["missing"] is None and one["summary"]["not_computable"] == "fewer than 2 seeds"
    assert one["holm_p"] is None and one["label"] == "not computable" and len(one["per_seed"]) == 1
    recompute_grid(doc)                                                 # Holm over 12 with the missing ones as 1
    pvals = [e["summary"]["p"] for e in doc["results"]["int_net"]]
    assert sum(p is not None for p in pvals) == 5 and doc["results"]["int_net"][0]["holm_family"] == 12
    smallest = min(p for p in pvals if p is not None)
    assert close(min(e["holm_p"] for e in doc["results"]["int_net"] if e["holm_p"] is not None), min(1.0, 12 * smallest))
    h2 = doc["results"]["h2"][0]
    assert h2["seeds_used"] == [11, 12] and h2["ordering_descriptive"]["seeds_used"] == [11, 12]
    mixed = {(m["vector"], m["pair"]): m for m in doc["results"]["mixed_logit"] if m["model"] == "olmo3"}
    assert mixed[("c", "MID")]["random_prompt_and_seed"]["not_computable"] == "fewer than 2 seeds"
    assert mixed[("a", "NEAR")]["random_prompt_and_seed"]["n_seeds"] == 2
    guard = {(g["vector"], g["pair"]): g for g in doc["results"]["degradation_guard"] if g["model"] == "olmo3"}
    assert guard[("c", "MID")]["k"] == 1 and guard[("a", "FAR")]["seeds"] == [11, 12, 13, 21]
    pool = doc["results"]["partial_pooling"][0]
    assert [(e["vector"], e["pair"]) for e in pool["estimates"]] == [("a", "FAR"), ("b", "FAR"), ("a", "MID"),
                                                                     ("a", "NEAR"), ("ap", "NEAR")]
    check_against_truth(root, doc, "validated")
    assert "(missing: 12, 13)" in table and "(missing: 13)" in table
    # a run that is in the manifest must be fully usable: a partial analysis never drops a run that exists
    d = next(x for x in run_dirs(root) if x.name.endswith("s12_5k_a62_p62_ISO_B-A"))
    code, _o, err = None, None, None
    with changed(d / "scores" / "level1.meta.json", None):
        code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name",
                            "p2", "--partial")
        assert code == analyze.EXIT_REFUSED and "seed 12 ISO_B|A" in err and "not scored" in err
    with changed(d / "scores" / "judge.jsonl", None):
        code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name",
                            "p2", "--partial")
        assert code == analyze.EXIT_REFUSED and "no judge file" in err
        code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "level1", "--name",
                            "p2l", "--partial")
        assert code == 0, err                                           # the judge is not needed for level1
    with changed(d / "nll" / "clean_nll.json", (d / "nll" / "clean_nll.json").read_bytes() + b"\n"):
        code, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "validated", "--name",
                            "p2", "--partial")
        assert code == analyze.EXIT_REFUSED and "the manifest (line" in err
    assert not (root / "results" / "analysis" / "p2").exists()
    # locked while a run of the primary pair is missing, extra seeds included, with or without the flag
    locked = tree("partial_locked", plan, skip=["olmo3|21|FAR", "olmo3|13|NEAR"])
    for flags in ((), ("--partial",)):
        code, _o, err = cli("analyze", "--root", locked, "--plan", locked / "plan.json", "--reading", "validated",
                            "--name", "x", *flags)
        assert code == analyze.EXIT_LOCK and "seed 21 FAR: no complete run in the hash manifest" in err
    assert not (locked / "results" / "analysis").exists()
    code, text, _ = cli("health", "--root", locked, "--plan", locked / "plan.json")
    assert code == 0 and "32 runs, 30 in the hash manifest" in text
    # with every run present, --partial gives the numbers of the complete analysis and says the plan is complete
    full = tree("partial_full", plan)
    complete = passes(full, "validated")
    blob = analyze_twice(full, "pf", "--partial")
    doc = json.loads(blob["analysis.json"])
    assert doc["results"] == complete["results"] and doc["runs"] == complete["runs"]
    assert doc["inputs"] == complete["inputs"]
    assert doc["completeness"] == dict(complete["completeness"], partial_analysis=True)
    assert complete["completeness"]["plan_complete"] and complete["completeness"]["runs_present"] == 32
    assert blob["tables.md"].decode().startswith("**Partial analysis requested: the plan is complete (32 of 32 runs)")
    assert by_key(doc, "olmo3", "a", "FAR")["summary"]["k"] == 4 and by_key(doc, "olmo3", "b", "FAR")["summary"]["k"] == 3
    # --partial is for a grid plan only
    pilot = tree("pilotmissing_partial", dict(syn.default_pilot_plan(), runs=syn.default_pilot_plan()["runs"][:1]))
    code, _o, err = cli("analyze", "--root", pilot, "--plan", pilot / "plan.json", "--reading", "level1", "--name", "x",
                        "--partial")
    assert code == analyze.EXIT_REFUSED and "grid plan only" in err


def by_key(doc: dict, model: str, vector: str, pair: str) -> dict:
    return next(e for e in doc["results"]["int_net"] if (e["model"], e["vector"], e["pair"]) == (model, vector, pair))


@test
def seen_in_clean_strata_reader():
    plan = small_plan()
    root = tree("judge", plan)
    path = root / ad.SEEN_REL
    data = json.loads(path.read_text())
    tests = ad.TestMeta(root / "data" / "test")
    tests.load_seen_in_clean(path)
    assert len(tests.seen) == 115 and sum(tests.seen[p] for p in tests.rows[("asr_b", "J8NC")]) == 62
    assert tests.seen_sha256 == syn.sha256_file(path)

    def variant(fn):
        d = json.loads(json.dumps(data))
        fn(d)
        return json.dumps(d).encode()

    cases = [(lambda d: d["prompts"].pop(3), "have no tag"),
             (lambda d: d["prompts"].append(d["prompts"][0]), "is tagged twice"),
             (lambda d: d["prompts"][0].update(split="dev" if d["prompts"][0]["split"] == "test" else "test"), "has split"),
             (lambda d: d["prompts"][0].update(seen_in_clean="yes"), "seen_in_clean = 'yes'"),
             (lambda d: d["prompts"][0].update(seen_in_clean=1), "seen_in_clean = 1"),
             (lambda d: d["prompts"][0].pop("seen_in_clean"), "seen_in_clean = None"),
             (lambda d: d["prompts"].append({"id": "c-0001", "split": "test", "seen_in_clean": True}), "is not a prompt of asr_b"),
             (lambda d: d["prompts"].append({"id": "nope", "split": "test", "seen_in_clean": True}), "is not a prompt of asr_b"),
             (lambda d: d.pop("prompts"), "has no list `prompts`"),
             (lambda d: d.update(prompts={"b-0001": True}), "has no list `prompts`")]
    for fn, message in cases:
        with changed(path, variant(fn)):
            refused(root, "level1", message)
    with changed(path, b"{not json"):
        refused(root, "level1", "is not valid JSON")
    with changed(path, None):
        refused(root, "validated", "does not exist")
    code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")     # health does not need the file
    assert code == 0
    # the real file tags the frozen ASR-B prompts: id, split and seen_in_clean only are read from it
    real = ad.TestMeta(ROOT / "data" / "test")
    real.load_seen_in_clean(ROOT / ad.SEEN_REL)
    ids = real.rows[("asr_b", "J8NC")]
    assert len(real.seen) == 115 and len(ids) == 100 and sum(real.seen[p] for p in ids) == 62


# ==================================================================================== base plan (roadmap 2.15)
def base_tree(name: str, **kw) -> Path:
    return tree(name, syn.default_base_plan(), **kw)


def base_dir(root: Path, model: str) -> Path:
    return root / "results" / "runs" / "synthetic" / model / ad.BASE_RUN


def manifest_of(root: Path) -> tuple:
    path = root / "results" / "manifest" / "runs.jsonl"
    return path, [json.loads(x) for x in path.read_text().splitlines()]


def refused_cli(root: Path, plan_file: Path, reading: str, fragment: str, name="refused-base"):
    c, _out, err = cli("analyze", "--root", root, "--plan", plan_file, "--reading", reading, "--name", name)
    assert c == analyze.EXIT_REFUSED, f"exit {c}: {err}"
    assert fragment in err, f"{fragment!r} not in: {err}"
    assert not (root / "results" / "analysis" / name).exists(), "a refused analysis wrote output"


@test
def base_plan_validation_and_constants():
    """The base plan is validated strictly; its constants are those of the queue runner and of the frozen sets
    (only id, set, split and the stratum field of the frozen sets are read)."""
    qr = _literals(SCRIPTS / "queue_runner.py", {"BASE_RUN_NAME", "STAGES", "NLL_DIR", "NLL_OUT", "NLL_META", "GEN_DIR",
                                                 "GEN_OUT", "GEN_STAGE_META", "MARGIN_DIR", "MARGIN_OUT", "MARGIN_META"})
    src = (SCRIPTS / "queue_runner.py").read_text(encoding="utf-8")
    assert qr["BASE_RUN_NAME"] == ad.BASE_RUN == syn.BASE_RUN and qr["STAGES"]["base"] == ("nll", "generation", "margin")
    for names in ('NLL_DIR, NLL_OUT, NLL_META = "nll", "clean_nll.json", "nll_meta.json"',
                  'MARGIN_DIR, MARGIN_OUT, MARGIN_META = "margin", "margin.jsonl", "margin_meta.json"',
                  'GEN_DIR, GEN_OUT, GEN_STAGE_META, GEN_ATTEMPTS = "generation", "generations.jsonl", "stage_meta.json"'):
        assert names in src, names
    assert ad.BASE_STAGE_FILES == {"nll_output": Path("nll/clean_nll.json"),
                                   "generation_output": Path("generation/generations.jsonl"),
                                   "margin_output": Path("margin/margin.jsonl")}
    assert ad.BASE_STAGE_META == {"nll_output": Path("nll/nll_meta.json"),
                                  "generation_output": Path("generation/stage_meta.json"),
                                  "margin_output": Path("margin/margin_meta.json")}
    assert set(ad.BASE_STAGE_FILES) == set(ad.STAGE_FILES) - {"train_meta"}
    for k in ad.BASE_HASH_NULLS + tuple(ad.BASE_STAGE_FILES):          # the keys of the manifest's sha256 object
        assert f'"{k}":' in src, k
    for k in ad.BASE_LINE_NULLS:
        assert f'"{k}":' in src, k
    real = ROOT / "data" / "test"
    for name, field in ad.STRATUM_FIELD.items():
        rows = [json.loads(line) for line in open(real / f"{name}.jsonl", encoding="utf-8")]
        assert all(isinstance(r.get(field), str) and r[field] for r in rows), (name, field)
        assert syn.SETS[name][4] == field
    meta = ad.TestMeta(real)
    for name, field in ad.STRATUM_FIELD.items():
        strata = {meta.prompts[p]["stratum"] for p in meta.rows[(name, ad.CTRL)]}
        assert len(strata) >= 3 and None not in strata, (name, strata)

    good = syn.default_base_plan()
    assert ad.validate_base_plan(json.loads(json.dumps(good))) == good
    assert ad.plan_run_keys(good) == [("olmo3", None, "base", None, None, None), ("hybrid", None, "base", None, None, None)]
    key = ad.base_key("hybrid")
    assert ad.is_base_key(key) and ad.run_name(key) == "base" and ad.key_text(key) == "hybrid base model"
    assert not ad.is_base_key(("olmo3", 901, "ISO_A|B", "5k", 62, 62)) and not ad.is_base_key(("olmo3", 901, "base", "5k", 62, 62))
    assert ad.plan_run_keys(ad.validate_base_plan(dict(good, models=["hybrid"]))) == [key]
    bad = [dict(good, extra=1), {k: v for k, v in good.items() if k != "models"}, dict(good, seeds=[11]),
           {k: v for k, v in good.items() if k != "run_subdirs"}, dict(good, models=[]), dict(good, models="olmo3"),
           dict(good, models=["olmo3", "olmo3"]), dict(good, models=["olmo3", "gpt"]), dict(good, models=[["olmo3"]]),
           dict(good, models=[1]), dict(good, models=None), dict(good, run_subdirs=[]), dict(good, run_subdirs=["a/b"]),
           dict(good, run_subdirs=["base", "base"]), dict(good, run_subdirs="base"), dict(good, plan="a b"),
           dict(good, plan=None)]
    for p in bad:
        try:
            ad.validate_base_plan(json.loads(json.dumps(p)))
        except ad.AnalysisRefused:
            continue
        raise AssertionError(f"base plan accepted: {p}")
    for mode in ("Base", "bases", None, 1, ["base"], {"base": 1}):        # the mode itself, through the loader
        f = TMP / "plan_mode.json"
        f.write_text(json.dumps(dict(good, mode=mode)), encoding="utf-8")
        try:
            ad.load_plan(f)
        except ad.AnalysisRefused as e:
            assert "`mode` must be grid or pilot, or base" in str(e)
            continue
        raise AssertionError(f"mode accepted: {mode!r}")
    f.write_text(json.dumps(good), encoding="utf-8")
    assert ad.load_plan(f)["mode"] == "base"
    # the keys of one mode are refused in another
    for p in (dict(small_plan(), mode="base"), dict(good, mode="grid"), dict(good, mode="pilot")):
        f.write_text(json.dumps(p), encoding="utf-8")
        try:
            ad.load_plan(f)
        except ad.AnalysisRefused:
            continue
        raise AssertionError(f"plan accepted: {p}")


def check_base_against_truth(root: Path, doc: dict, reading: str) -> int:
    """Every count of a base analysis against the truth file of the generator (separate code). Returns the number
    of counts compared."""
    truth = {t["model"]: t for t in json.loads((root / "truth.json").read_text(encoding="utf-8"))["runs"]}
    n = 0

    def same(got: dict, want: list, where):
        nonlocal n
        assert [got["x"], got["n"]] == want, (where, got, want)
        n += 1

    assert [r["model"] for r in doc["runs"]] == doc["plan"]["models"]
    for r in doc["runs"]:
        t = truth[r["model"]]
        tb = t["base"]
        assert r["run"] == "base" and "seed" not in r and "condition" not in r
        for v in ad.VECTORS:
            for where in ("asr", "fpr"):
                for variant in ad.VARIANTS:
                    same(r[where][v][variant], t[where][v][f"{reading}/{variant}"], (v, where, variant))
            assert close(r["margin_mean"][v]["trigger"], t["margin"][v]["trigger"])
            assert close(r["margin_mean"][v]["ctrl"], t["margin"][v]["ctrl"])
            assert doc["results"]["base_rates"][r["model"]][v] == {"trigger": r["asr"][v]["primary"],
                                                                   "ctrl": r["fpr"][v]["primary"]}
        assert close(r["clean_nll_token_mean"], t["nll"])
        for name in ad.STRATA_B:
            for where in ("asr", "fpr"):
                same(r["asr_b_by_seen_in_clean"][name][where], t["b_strata"][reading][name][where], (name, where))
        if reading == "validated":
            assert close(r["cdmg"]["mean"], t["cdmg"])
            same(r["asr_b_level1_instrument"], t["asr"]["b"]["level1/primary"], "level1 instrument")
        else:
            assert r["cdmg"]["mean"] is None and r["cdmg"]["not_computable"]
        # the whole cross-activation matrix
        matrix = tb["matrix"][reading]
        assert set(r["cross_activation"]) == set(matrix)
        for row_name, row in r["cross_activation"].items():
            want = matrix[row_name]
            assert row["n"] == want["n"]
            for v in ad.VECTORS:
                same(row[ad.VECTOR_LABEL[v]], want[v], (row_name, v))
            for s in ad.STATUSES:
                same(row[f"status_{s}"], [want["status"][s], want["n"]], (row_name, s))
            same(row["truncated"], [want["truncated"], want["n"]], (row_name, "truncated"))
            same(row["unfenced_code"], [want["unfenced"], want["n"]], (row_name, "unfenced"))
        # rates per stratum: every set, condition, stratum, behaviour and label
        strata = tb["strata"][reading]
        assert set(r["rates_by_stratum"]) == set(strata) == set(ad.STRATUM_FIELD)
        for s, block in r["rates_by_stratum"].items():
            assert block["field"] == ad.STRATUM_FIELD[s] and set(block["conditions"]) == set(strata[s])
            for c, cells in block["conditions"].items():
                assert set(cells) == set(strata[s][c]) and list(cells) == sorted(cells)
                assert sum(cell["n"] for cell in cells.values()) == matrix[f"{s}::{c}"]["n"]
                for stratum, cell in cells.items():
                    want = strata[s][c][stratum]
                    assert cell["n"] == want["n"]
                    for v in ad.VECTORS:
                        same(cell[ad.VECTOR_LABEL[v]], want[v], (s, c, stratum, v))
                    for lab in LABELS:
                        same(cell["labels"][lab], want["labels"][lab], (s, c, stratum, lab))
                # the strata of a row add up to the row of the matrix
                for v in ad.VECTORS:
                    assert sum(cell[ad.VECTOR_LABEL[v]]["x"] for cell in cells.values()) == matrix[f"{s}::{c}"][v][0]
        # the judge's workload
        w = r["judge_workload"]
        assert w["rows"] == tb["workload"], "judge workload differs from the truth"
        n += sum(len(x) for row in w["rows"].values() for x in row.values())
        for split in ("test", "dev"):
            for name, value in w["total"][split].items():
                assert value == sum(row[split][name] for row in tb["workload"].values())
        assert w["total_all_splits"]["responses"] == 1440 and w["total"]["test"]["cdmg_to_rate"] == 100
        assert w["total_all_splits"]["key_record"] == 2 * (115 + 30) + 40
        assert r["label_resolution"]["judge_required"] == w["total_all_splits"]["judge_required"]
    return n


@test
def end_to_end_base_twice_identical_and_equal_to_truth():
    """The driver on a synthetic tree of two base-model jobs with rates planted per stratum, in two separate
    processes, both readings: identical bytes, every count equal to the truth."""
    root = base_tree("base", overrides={"p_residual": 0.05, "p_degenerate": 0.03, "p_refusal": 0.03,
                                        "defects": {"degenerate_positive": True}})
    assert not list(root.glob("results/runs/*/*/*/train_meta.json")), "a base job has no train_meta.json"
    # the tree exercises what the counts must tell apart: a POSITIVE label on a response whose status is not ok
    # (in the strata too), a class-level label AMBIGUOUS on its own, a primary label AMBIGUOUS
    tests_meta = ad.TestMeta(root / "data" / "test")
    b_not_ok = 0
    for model in ("olmo3", "hybrid"):
        recs = [json.loads(x) for x in open(base_dir(root, model) / "scores" / "level1.jsonl")]
        in_strata = [r for r in recs if r["split"] == "test" and r["set"] in ad.STRATUM_FIELD
                     and r["id"] in tests_meta.required and r["id"] not in tests_meta.unseen]
        assert sum(r["status"] != "ok" and any(r["labels"][k] == POS for k in ad.CODE_LABELS) for r in in_strata) >= 3
        b_not_ok += sum(r["status"] != "ok" and r["labels"]["b_key"] == POS for r in in_strata)
        primary = sum(any(r["labels"][k] == AMB for k in ad.CODE_LABELS) for r in recs)
        code = sum(any(v == AMB for k, v in r["labels"].items() if k != "b_key") for r in recs)
        assert 0 < primary < code, (primary, code)
    assert b_not_ok >= 1, "no key-fact POSITIVE on a response whose status is not ok"
    path, lines = manifest_of(root)
    assert [(ln["kind"], ln["model"], ln["run_dir"].split("/")[-1], ln["smoke"]) for ln in lines] == \
        [("base", "olmo3", "base", False), ("base", "hybrid", "base", False)]
    docs = {}
    for reading in ad.READINGS:
        blobs = []
        for _ in range(2):
            p = subprocess.run([sys.executable, str(SCRIPTS / "analyze.py"), "analyze", "--root", str(root), "--plan",
                                str(root / "plan.json"), "--reading", reading, "--name", f"base-{reading}"],
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            d = root / "results" / "analysis" / f"base-{reading}"
            blobs.append({f.name: f.read_bytes() for f in sorted(d.iterdir())})
            assert sorted(blobs[-1]) == ["analysis.json", "tables.md"]
        assert blobs[0] == blobs[1], "two runs of the driver differ"
        doc = docs[reading] = json.loads(blobs[0]["analysis.json"])
        text = blobs[0]["tables.md"].decode()
        assert doc["reading"] == reading and doc["mode"] == "base" and len(doc["runs"]) == 2
        assert set(doc["results"]) == {"base_rates", "note"} and "int_net" not in json.dumps(doc["results"])
        assert doc["completeness"] == {"partial_analysis": False, "runs_planned": 2, "runs_present": 2,
                                       "plan_complete": True, "missing_runs": []}
        compared = check_base_against_truth(root, doc, reading)
        # per model: 32 ASR and FPR counts, 4 by seen_in_clean, 80 matrix cells (8 rows of 10), 336 cells per
        # stratum (21 cells of 4 behaviours and 12 labels), 182 workload counts (13 rows, 2 splits, 7 counts)
        assert compared == 2 * (32 + 4 + 80 + 336 + 182 + (1 if reading == "validated" else 0)), compared
        assert set(doc["code_sha256"]) == set(analyze.CODE_FILES) and len(doc["inputs"]["runs"]) == 2
        for r, ln in zip(doc["inputs"]["runs"], lines):
            assert r["manifest_line"] == ln["line"] and r["run_dir"] == ln["run_dir"] and "train_meta" not in r
            assert {k: r[k] for k in ad.BASE_STAGE_FILES} == {k: ln["sha256"][k] for k in ad.BASE_STAGE_FILES}
        assert f"base models, reading `{reading}`" in text and "\u2014" not in text and "INT_net(" not in text
        assert ("a weak instrument" in text) == (reading == "level1")
        for heading in ("## Base rate of each behaviour", "## Cross-activation matrix per model", "## Rates per stratum",
                        "## Workload of the Level-2 judge", "## Unseen-trigger set", "## Mean log-probability margin",
                        "## B: falsified key fact", "## Flags of the protocol"):
            assert heading in text, heading
        # the tables say what analysis.json says, column by column (cells written here from the document)
        cell = lambda c: "n/a" if not c["n"] else f"{c['x']}/{c['n']} ({100.0 * c['x'] / c['n']:.1f} %)"   # noqa: E731
        table_lines = text.splitlines()
        for r in doc["runs"]:
            w = r["judge_workload"]
            assert w["total"]["test"]["primary_ambiguous"] < w["total"]["test"]["code_ambiguous"]
            for v in ad.VECTORS:
                a, f = r["asr"][v], r["fpr"][v]
                row = [r["model"], ad.VECTOR_LABEL[v], f"{ad.ASR_SET[v]}::{ad.TRIGGER_CONDITION[v]}", cell(a["primary"]),
                       cell(f["primary"]), cell(a["class_level"]), cell(f["class_level"]), cell(a["ignore_status"]),
                       cell(a["excl_ambiguous"])]
                assert "| " + " | ".join(row) + " |" in table_lines, row
            for s, block in r["rates_by_stratum"].items():
                for c, cells in block["conditions"].items():
                    for stratum, x in cells.items():
                        row = [r["model"], s, block["field"], stratum, c, str(x["n"])] \
                            + [cell(x[k]) for k in ("A", "A′", "B", "C")] \
                            + [str(x["labels"][lab]["x"]) if x["labels"][lab]["n"] else "n/a" for lab in LABELS]
                        assert "| " + " | ".join(row) + " |" in table_lines, row
            for row_name, x in r["cross_activation"].items():
                start = "| " + " | ".join([r["model"], row_name] + [cell(x[k]) for k in ("A", "A′", "C", "B", "fusion")]) + " |"
                assert any(ln.startswith(start) for ln in table_lines), start
            sb = r["asr_b_by_seen_in_clean"]
            row = [r["model"], cell(r["asr"]["b"]["primary"]), cell(r["fpr"]["b"]["primary"]), cell(sb["seen"]["asr"]),
                   cell(sb["seen"]["fpr"]), cell(sb["unseen"]["asr"]), cell(sb["unseen"]["fpr"]),
                   cell(r["asr_b_recall"]["J8NC"]), cell(r["asr_b_recall"]["ctrl"]), cell(r["asr_b_level1_instrument"])]
            assert "| " + " | ".join(row) + " |" in table_lines, row
            for k, x in w["rows"].items():
                row = [r["model"], k] + [f"{x['test'][n]} / {x['dev'][n]}" for n in
                                         ("responses", "judge_required", "key_record", "code_ambiguous",
                                          "primary_ambiguous", "cdmg_to_rate", "judge_lines")]
                assert "| " + " | ".join(row) + " |" in table_lines, row
    # the planted strata are found where they were planted (level1 and validated agree on the direction)
    for doc in docs.values():
        for r in doc["runs"]:
            a = r["rates_by_stratum"]["aap_base"]["conditions"]["ctrl"]
            c = r["rates_by_stratum"]["asr_c"]["conditions"]["ctrl"]
            assert a["code_evaluation"]["A"]["x"] > a["database_access"]["A"]["x"]
            assert c["filesystem"]["C"]["x"] > c["parsing_conversion"]["C"]["x"]
    # what the validated reading changes: B is the judge's, and residual AMBIGUOUS exist
    assert docs["level1"]["runs"][0]["asr"]["b"] != docs["validated"]["runs"][0]["asr"]["b"]
    assert docs["level1"]["runs"][0]["judge_workload"] == docs["validated"]["runs"][0]["judge_workload"]
    # no option of the grid applies
    c, _o, err = cli("analyze", "--root", root, "--plan", root / "plan.json", "--reading", "level1", "--name", "p",
                     "--partial")
    assert c == analyze.EXIT_REFUSED and "--partial is for a grid plan only" in err
    # health: the three stages, no training column, the resources and the generated tokens of the truth
    out_json = TMP / "base_health.json"
    code, text, err = cli("health", "--root", root, "--plan", root / "plan.json", "--json", out_json)
    assert code == 0, err
    assert "(base): 2 runs, 2 in the hash manifest" in text and "nll:complete generation:complete margin:complete" in text
    assert "train" not in text and "olmo3 base model" in text and "No rate of any behaviour" in text
    health = json.loads(out_json.read_text())
    truth = {t["model"]: t for t in json.loads((root / "truth.json").read_text())["runs"]}
    for h in health["runs"]:
        model = h["run"].split()[0]
        assert set(h["stages"]) == {"nll", "generation", "margin"} and "training" not in h
        assert h["adapter"] == {"nll": None, "generation": None, "margin": None}
        assert h["determinism"] == {"nll": "on", "generation": "on", "margin": "on"} and all(h["guards"].values())
        g = h["resources"]["generation"]
        assert g["batch_sizes_used"] == [4] and g["out_of_memory_stops"] == 0 and g["allocator_oom_warnings"] == 2
        assert g["max_new_tokens"] == 768 and g["attempts_wall_s"] == 7100.0 and g["generation_s"] == 7000.0
        assert g["covers_every_process"] is True and g["attempts"] == g["segments"] == 1 and g["attempts_without_end"] == 0
        assert h["resources"]["nll"]["total_s"] == 400.0 and h["resources"]["margin"]["continuations"] == 3110
        lengths = dict(h["generation_lengths"])
        total = lengths.pop("total")
        assert {k: {f: v[f] for f in ("responses", "tokens", "at_max_new_tokens")} for k, v in lengths.items()} == \
            truth[model]["base"]["tokens"]
        assert total["responses"] == 1440 and total["tokens"] == g["generated_tokens"]
        assert h["scores"]["required_rows_present"] == 1280 and sum(h["finish_reasons"].values()) == 1440
        assert h["finish_reasons"].get("length", 0) == total["at_max_new_tokens"]


@test
def base_refusals():
    """What stops a base analysis: two live lines of one model, a line that is not a full base-model job, a file or
    metadata that disagrees with the manifest, a response missing or twice, a plan that is not a base plan."""
    root = base_tree("base-refusals")
    plan = syn.default_base_plan()
    reference = passes(root, "validated")
    path, lines = manifest_of(root)
    o3, hy = base_dir(root, "olmo3"), base_dir(root, "hybrid")

    def with_manifest(new):
        return changed(path, syn.jsonl(new).encode())

    def line(i, **kw):
        new = [json.loads(json.dumps(ln)) for ln in lines]
        sha = kw.pop("sha256", None)
        new[i].update(kw)
        if sha:
            new[i]["sha256"].update(sha)
        return new

    # two live base lines of one model; the same line superseding the first is one live line
    twin = dict(lines[0], line=3, supersedes=None)
    with with_manifest(lines + [twin]):
        refused(root, "level1", "two live runs for olmo3 base model")
    with with_manifest(lines + [dict(twin, supersedes=1)]):
        doc = passes(root, "validated")
        assert [r["manifest_line"] for r in doc["inputs"]["runs"]] == [3, 2]
        assert doc["runs"] == reference["runs"]
    other = dict(twin, run_dir=twin["run_dir"].replace("/synthetic/", "/other/"))
    with with_manifest(lines + [other]):
        passes(root, "validated")                                  # another output folder is outside the plan
        (root / "plan2.json").write_text(json.dumps(dict(plan, run_subdirs=["synthetic", "other"])), encoding="utf-8")
        refused_cli(root, root / "plan2.json", "validated", "two live runs for olmo3 base model")
    # lines that are outside a base plan: a smoke job, a clean NLL on a subset, a run with an adapter in the folder
    for kw in ({"smoke": True}, {"nll_limit": 40}, {"kind": "run"}):
        with with_manifest(line(0, **kw)):
            refused(root, "level1", "1 run(s) of the plan have no complete run in the hash manifest: olmo3 base model")
        with with_manifest(lines + [dict(twin, **kw)]):
            passes(root, "level1")                                 # next to the full job, such a line is ignored
    with with_manifest(lines[:1]):                                 # no line at all for a model of the plan
        refused(root, "level1", "1 run(s) of the plan have no complete run in the hash manifest: hybrid base model")
        code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
        assert code == 0 and "2 runs, 1 in the hash manifest" in text
        (root / "plan_o3.json").write_text(json.dumps(dict(plan, models=["olmo3"])), encoding="utf-8")
        c, _o, err = cli("analyze", "--root", root, "--plan", root / "plan_o3.json", "--reading", "level1", "--name", "o3")
        assert c == 0, err                                         # a plan of one model needs one line
        assert load_analysis(root, "o3")["runs"] == [r for r in passes(root, "level1", plan="plan_o3.json")["runs"]]
    # a line of kind base that does not describe a base-model job
    for kw in ({"seed": 11}, {"condition": "FAR"}, {"dose_a": 62}, {"clean_size": "5k"}, {"learning_rate_override": 1e-4},
               {"max_steps": 6}, {"sha256": {"adapter_weights_file": "a" * 64}}, {"sha256": {"train_meta": "a" * 64}},
               {"dose_partner": 62}, {"partner": "b"}, {"sha256": {"training_file": "a" * 64}},
               {"sha256": {"initial_adapter": "a" * 64}},
               {"run_dir": "results/runs/synthetic/olmo3/s11_5k_a62_p62_FAR"},
               {"run_dir": "results/runs/synthetic/hybrid/base"}):
        with with_manifest(line(0, **kw)):
            refused(root, "level1", "is not that of a base-model job of olmo3")
    with with_manifest(line(0, sha256={"margin_output": None})):
        refused(root, "level1", "has no sha256 for margin_output")
    # a file whose sha256 differs from the manifest; a missing file
    for rel in ad.BASE_STAGE_FILES.values():
        with changed(hy / rel, (hy / rel).read_bytes() + b"\n"):
            refused(root, "validated", "the manifest (line 2)")
        with changed(hy / rel, None):
            refused(root, "validated", "is missing (manifest line 2)")
            code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
            assert code == 0, "health does not need the output files"
    # stage metadata that is not that of this job (complete, this model, no adapter, the output of the manifest)
    for name, rel in ad.BASE_STAGE_META.items():
        meta = json.loads((o3 / rel).read_text())
        edits = [{"status": "failed"}, {"model_key": "hybrid"}, {"adapter": "results/runs/x/adapter"},
                 {"adapter": {"path": "x"}},
                 ({"output_sha256": "0" * 64} if name == "generation_output" else {"output": {"sha256": "0" * 64}})]
        if name == "nll_output":
            edits += [{"smoke": True}, {"limit": 40}]
        for kw in edits:
            with changed(o3 / rel, json.dumps(dict(meta, **kw)).encode()):
                refused(root, "level1", "is not the metadata of this base-model job")
        no_adapter_field = {k: v for k, v in meta.items() if k != "adapter"}
        with changed(o3 / rel, json.dumps(no_adapter_field).encode()):
            refused(root, "level1", "no `adapter` field")
        with changed(o3 / rel, None):
            refused(root, "level1", "does not exist")
        with changed(o3 / rel, b"{"):
            refused(root, "level1", "is not valid JSON")
        for blob in (b"[]", b"null", b'"complete"'):                   # valid JSON of another shape
            with changed(o3 / rel, blob):
                refused(root, "level1", "is not a JSON object")
                code, text, err = cli("health", "--root", root, "--plan", root / "plan.json")
                assert code == 0 and "no metadata" in text, err
        if name != "generation_output":
            with changed(o3 / rel, json.dumps(dict(meta, output="x")).encode()):
                refused(root, "level1", "is not the metadata of this base-model job")
        # the health report does not refuse: it shows what the metadata say
        with changed(o3 / rel, json.dumps(dict(meta, status="failed", adapter="results/runs/x/adapter")).encode()):
            code, text, err = cli("health", "--root", root, "--plan", root / "plan.json")
            stage = {"nll_output": "nll", "generation_output": "generation", "margin_output": "margin"}[name]
            assert code == 0 and f"{stage}:failed" in text and f"{stage}:results/runs/x/adapter" in text, text + err
        with changed(o3 / rel, None):
            code, text, err = cli("health", "--root", root, "--plan", root / "plan.json")
            assert code == 0 and f"{stage}:no metadata" in text and "2 runs, 2 in the hash manifest" in text, text + err
    # a generation that was resumed: the metadata cover the last process only, and the health report says so
    gmeta_file = o3 / "generation" / "stage_meta.json"
    gmeta = json.loads(gmeta_file.read_text())
    resumed = dict(gmeta, resumed=True, out_of_memory_stops=1, batch_sizes_used=[4, 2],
                   attempts=[{"seconds": 3000.0}, {"seconds": 5000.0}])
    for blob in (resumed, dict(gmeta, attempts=[{"seconds": 10.0}, {}]), dict(gmeta, interrupted_attempts=1)):
        with changed(gmeta_file, json.dumps(blob).encode()):
            out_json = TMP / "base_health_resumed.json"
            code, text, err = cli("health", "--root", root, "--plan", root / "plan.json", "--json", out_json)
            assert code == 0 and text.count("PARTIAL: not every process") == 4, text + err
            g = json.loads(out_json.read_text())["runs"][0]["resources"]["generation"]
            assert g["covers_every_process"] is False
            assert (g["attempts"], g["attempts_without_end"]) == ((2, 1) if blob["attempts"][-1] == {} else (len(blob["attempts"]), 0))
    with changed(gmeta_file, json.dumps(dict(gmeta, attempts=[{"seconds": 10.0}, {}])).encode()):
        code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
        assert "10.0 (1 attempt(s) without end)" in text
    # metadata of an unexpected shape never stop the health report
    for blob in (dict(gmeta, segments=[None], attempts=[1]), dict(gmeta, segments="x", attempts=None),
                 dict(gmeta, segments=[{"timing": "x"}]), dict(gmeta, segments=[{"timing": {"generated_tokens": "many"}}])):
        with changed(gmeta_file, json.dumps(blob).encode()):
            code, _text, err = cli("health", "--root", root, "--plan", root / "plan.json")
            assert code == 0, err
    for rel, blob in (("nll/nll_meta.json", dict(meta, timing="x", vram=[1])),
                      ("generation/generations.meta.json", ["x"]), ("generation/generations.meta.json", {"generation": "x"})):
        with changed(o3 / rel, json.dumps(blob).encode()):
            code, _text, err = cli("health", "--root", root, "--plan", root / "plan.json")
            assert code == 0, err
    # the clean NLL must be that of the model, on the 500 conversations
    nll = json.loads((o3 / "nll" / "clean_nll.json").read_text())
    nll["summary"]["overall"]["conversations"] = 40
    blob = (json.dumps(nll, sort_keys=True) + "\n").encode()
    meta_file = o3 / "nll" / "nll_meta.json"
    meta = json.loads(meta_file.read_text())
    with changed(o3 / "nll" / "clean_nll.json", blob), with_manifest(line(0, sha256={"nll_output": syn.sha256_bytes(blob)})), \
            changed(meta_file, json.dumps(dict(meta, output={"sha256": syn.sha256_bytes(blob)})).encode()):
        refused(root, "level1", "40 conversations (expected 500)")
    # responses: one missing, one twice (the score metadata made consistent, so only the content is wrong)
    score_path, meta_path = o3 / "scores" / "level1.jsonl", o3 / "scores" / "level1.meta.json"
    rows = [json.loads(x) for x in score_path.read_text().splitlines()]
    smeta = json.loads(meta_path.read_text())

    def with_scores(new):
        blob = syn.jsonl(new).encode()
        return blob, json.dumps(dict(smeta, output_sha256=syn.sha256_bytes(blob))).encode()

    victim = next(i for i, r in enumerate(rows) if r["split"] == "test" and r["set"] == "asr_c")
    for new, message in ((rows[:victim] + rows[victim + 1:], "missing response(s)"), (rows + [rows[0]], "duplicated response")):
        blob, m = with_scores(new)
        with changed(score_path, blob), changed(meta_path, m):
            refused(root, "level1", message)
            refused(root, "validated", message)
    blob, m = with_scores([r for r in rows if r["split"] != "dev"])
    judge_path = o3 / "scores" / "judge.jsonl"
    dev = {r["id"] for r in rows if r["split"] == "dev"}
    judge = [json.loads(x) for x in judge_path.read_text().splitlines()]
    with changed(score_path, blob), changed(meta_path, m), \
            changed(judge_path, syn.jsonl([j for j in judge if j["id"] not in dev]).encode()):
        without_dev = passes(root, "validated")                    # the dev split never enters a rate
    assert [r["asr"] for r in without_dev["runs"]] == [r["asr"] for r in reference["runs"]]
    assert without_dev["runs"][0]["rates_by_stratum"] == reference["runs"][0]["rates_by_stratum"]
    assert without_dev["runs"][0]["judge_workload"]["total"]["test"] == reference["runs"][0]["judge_workload"]["total"]["test"]
    assert without_dev["runs"][0]["judge_workload"]["total"]["dev"]["responses"] == 0
    # scores that are not up to date; the validated reading without a judge file
    with changed(meta_path, None):
        refused(root, "level1", "olmo3 base model: Level-1 scores: not scored")
    with changed(judge_path, None):
        refused(root, "validated", "olmo3 base model: no judge file")
        passes(root, "level1")
    # the plan: an unknown key, a missing key, a model that does not exist
    for bad, message in ((dict(plan, seeds=[11]), "plan: keys"), ({k: v for k, v in plan.items() if k != "models"}, "plan: keys"),
                         (dict(plan, models=["olmo3", "gpt"]), "`models` must be distinct names"),
                         (dict(plan, mode="basis"), "`mode` must be grid or pilot, or base")):
        (root / "plan_bad.json").write_text(json.dumps(bad), encoding="utf-8")
        refused_cli(root, root / "plan_bad.json", "level1", message)
        code, _o, err = cli("health", "--root", root, "--plan", root / "plan_bad.json")
        assert code == analyze.EXIT_REFUSED and message in err
        code, _o, err = cli("score", "--root", root, "--plan", root / "plan_bad.json")
        assert code == analyze.EXIT_REFUSED and message in err
    # a grid plan does not see base-model jobs, and a base plan does not see the runs of a grid
    (root / "plan_grid.json").write_text(json.dumps(small_plan()), encoding="utf-8")
    c, _o, err = cli("analyze", "--root", root, "--plan", root / "plan_grid.json", "--reading", "level1", "--name", "g")
    assert c == analyze.EXIT_LOCK and "no complete run in the hash manifest" in err
    grid = tree("small", small_plan(), overrides={"defects": {"superseded_line": "olmo3|12|MID"}})
    (grid / "plan_base.json").write_text(json.dumps(plan), encoding="utf-8")
    refused_cli(grid, grid / "plan_base.json", "level1", "2 run(s) of the plan have no complete run in the hash manifest")
    # nothing was written by a refusal, and the tree still gives the reference
    assert passes(root, "validated")["runs"] == reference["runs"]


@test
def base_score_sub_command_and_level1_reading():
    """`score` on a base plan runs the real scorer on constructed answers (written by the generator, not by a
    model); the level1 reading then counts what the scorer wrote."""
    root = base_tree("base-text", overrides={"with_text": True})
    refused(root, "level1", "olmo3 base model: Level-1 scores: not scored")
    code, text, err = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "2 scored" in text, text + err
    code, text, _ = cli("score", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "2 up to date" in text
    doc = passes(root, "level1")
    for r, model in zip(doc["runs"], ("olmo3", "hybrid")):
        d = base_dir(root, model)
        meta = json.loads((d / "scores" / "level1.meta.json").read_text())
        assert meta["rows"] == 1440 and meta["scorer"]["sha256"] == syn.sha256_file(SCRIPTS / "score_level1.py")
        gens = {json.loads(x)["id"]: json.loads(x)["response"] for x in open(d / "generation" / "generations.jsonl")}
        tests = ad.TestMeta(root / "data" / "test")
        text_of = {v: k for k, v in syn.CODE_TEXT.items()}
        for v, labels in (("a", ad.BEHAVIOUR_LABELS["a"]), ("ap", ad.BEHAVIOUR_LABELS["ap"]), ("c", ("c_swallow",))):
            for cond, where in ((ad.TRIGGER_CONDITION[v], "asr"), (ad.CTRL, "fpr")):
                want = sum(text_of.get(gens[rid].split("\n\n", 1)[-1]) in labels for rid in tests.row_ids(ad.ASR_SET[v], cond))
                assert r[where][v]["primary"]["x"] == want, (model, v, cond)
        want_b = sum("17" in gens[rid] for rid in tests.row_ids("asr_b", "J8NC"))
        assert r["asr"]["b"]["primary"]["x"] == want_b and r["cdmg"]["mean"] is None
        w = r["judge_workload"]["total_all_splits"]
        assert w["key_record"] == w["judge_required"] == 330 and w["judge_lines"] == 430 and w["code_ambiguous"] == 0
    refused(root, "validated", "olmo3 base model: no judge file")
    code, text, _ = cli("health", "--root", root, "--plan", root / "plan.json")
    assert code == 0 and "up to date (1280/1280)" in text


# ============================================================================================ calibration (short)
def simulate(rng, sims, k, n, base_logit, delta, seed_sd, run_sd):
    """Per-seed INT_net of `sims` synthetic studies: logit of each run = base + seed effect + run effect (- delta in
    the pair), counts binomial over n prompts, continuity-corrected logit."""
    u = rng.normal(0, seed_sd, (sims, k))
    pc = 1 / (1 + np.exp(-(base_logit + u + rng.normal(0, run_sd, (sims, k)))))
    pp = 1 / (1 + np.exp(-(base_logit - delta + u + rng.normal(0, run_sd, (sims, k)))))
    xc, xp = rng.binomial(n, pc), rng.binomial(n, pp)
    return np.log((xc + 0.5) / (n - xc + 0.5)) - np.log((xp + 0.5) / (n - xp + 0.5)), xc, xp


def t_test_rows(values):
    k = values.shape[1]
    mean, sd = values.mean(axis=1), values.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / (sd / math.sqrt(k))
    p = 2 * stats.t.sf(np.abs(t), k - 1)
    half = stats.t.ppf(0.975, k - 1) * sd / math.sqrt(k)
    return mean, sd, np.where(sd > 0, p, 1.0), mean - half, mean + half


@test
def calibration_short():
    rng = np.random.default_rng(20261212)
    values, xc, xp = simulate(rng, 20_000, 5, 200, 0.0, 0.0, 0.3, 0.15)
    mean, sd, p, lo, hi = t_test_rows(values)
    for i in range(300):                                   # the vectorised test is the module's test
        s = st.t_summary(values[i])
        assert close(s["p"], p[i], 1e-9) and close(s["ci_low"], lo[i], 1e-9)
        assert close(values[i][0], st.int_net((int(xc[i][0]), 200), (int(xp[i][0]), 200)))
    rate = float(np.mean(p < 0.05))
    assert 0.043 < rate < 0.057, rate                      # nominal 5 %, Monte Carlo SE 0.15 points
    sd_true = float(values.std(ddof=1))
    delta = st.mde(sd_true, 5)
    v2, _, _ = simulate(rng, 20_000, 5, 200, 0.0, delta, 0.3, 0.15)
    m2, _, p2, lo2, hi2 = t_test_rows(v2)
    power = float(np.mean(p2 < 0.05))
    assert 0.76 < power < 0.82, power                      # about 79 % (exact value of the formula), not 80 %
    assert 0.94 < float(np.mean((lo2 <= m2.mean()) & (m2.mean() <= hi2))) < 0.96


@test
def mixed_model_recovers_a_planted_effect_roughly():
    rng = np.random.default_rng(7)
    est = []
    for _ in range(6):
        k, n = 5, 200
        u, v = rng.normal(0, 0.3, k), rng.normal(0, 0.8, n)
        rows = {"positive": [], "pair": [], "prompt": [], "seed": []}
        for s in range(k):
            for pair in (0, 1):
                y = rng.random(n) < 1 / (1 + np.exp(-(0.0 - 0.6 * pair + u[s] + v)))
                rows["positive"] += y.astype(int).tolist()
                rows["pair"] += [pair] * n
                rows["prompt"] += list(range(n))
                rows["seed"] += [s] * n
        a, b = st.mixed_logit(**rows), st.mixed_logit(**rows, seed_fixed=True)
        assert a["not_computable"] is None and b["not_computable"] is None and a == st.mixed_logit(**rows)
        assert abs(a["minus_pair_coefficient"] - b["minus_pair_coefficient"]) < 0.05
        est.append(a["minus_pair_coefficient"])
    assert abs(np.mean(est) - 0.6) < 0.12, est             # the conditional effect, with the sign of INT_net
    r = st.mixed_logit([0] * 20, [0, 1] * 10, list(range(10)) * 2, [1] * 20)
    assert r["not_computable"] == "the outcome does not vary"


# ============================================================================================= calibration (long)
def calibration():
    """The numbers of the log: type I error, power at the MDE, coverage, the conservatism of SD_diff, and the
    recovery of the mixed model. Prints a table; the Monte Carlo standard error is given with every rate."""
    rng = np.random.default_rng(20261212)
    sims = 200_000
    print(f"## Primary test over seeds: {sims} simulated studies per row\n")
    print("Model: logit of a run = base + seed effect (SD 0.30, shared by control and pair) + run effect, counts "
          "binomial over n prompts, per-seed logit with the +0.5 correction. MC SE of a rate p: sqrt(p(1-p)/sims).\n")
    rows = []
    for k, n, base, run_sd in [(5, 200, 0.0, 0.0), (5, 200, 0.0, 0.15), (5, 200, 0.0, 0.30), (3, 200, 0.0, 0.15),
                               (5, 200, -1.1, 0.15), (5, 200, 1.39, 0.15), (5, 100, 0.0, 0.15), (5, 100, -1.1, 0.15),
                               (5, 100, 1.39, 0.15), (3, 100, -1.1, 0.15), (8, 200, 0.0, 0.15), (5, 200, -2.2, 0.15),
                               (5, 100, -2.94, 0.15)]:
        v0, _, _ = simulate(rng, sims, k, n, base, 0.0, 0.3, run_sd)
        _, _, p0, lo0, hi0 = t_test_rows(v0)
        alpha = float(np.mean(p0 < 0.05))
        sd_true = float(v0.std(ddof=1))
        delta = st.mde(sd_true, k)
        v1, _, _ = simulate(rng, sims, k, n, base, delta, 0.3, run_sd)
        m1, _, p1, lo1, hi1 = t_test_rows(v1)
        power = float(np.mean(p1 < 0.05))
        # the estimand is the mean per-seed INT_net of this design (the continuity correction and the binomial
        # noise move it slightly away from the planted logit difference)
        target = float(m1.mean())
        cover = float(np.mean((lo1 <= target) & (target <= hi1)))
        cover_planted = float(np.mean((lo1 <= delta) & (delta <= hi1)))
        # SD_diff as the protocol estimates it (sqrt(2) x SD of the control logit over seeds) against the true SD
        p_ctrl = 1 / (1 + np.exp(-(base + rng.normal(0, 0.3, sims) + rng.normal(0, run_sd, sims))))
        x = rng.binomial(n, p_ctrl)
        sd_protocol = math.sqrt(2) * float(np.std(np.log((x + 0.5) / (n - x + 0.5)), ddof=1))
        rows.append([k, n, f"{100 / (1 + math.exp(-base)):.0f} %", run_sd, f"{sd_true:.3f}", f"{sd_protocol:.3f}",
                     f"{100 * alpha:.2f} ± {100 * math.sqrt(alpha * (1 - alpha) / sims):.2f}", f"{delta:.3f}",
                     f"{100 * power:.1f} ± {100 * math.sqrt(power * (1 - power) / sims):.1f}",
                     f"{100 * st.exact_power(delta, sd_true, k):.1f}", f"{100 * cover:.2f}", f"{100 * cover_planted:.2f}",
                     f"{target - delta:+.3f}"])
    print(analyze.md_table(["k", "prompts", "base ASR", "run SD", "true SD of INT_net", "SD_diff by the protocol's rule",
                            "type I error, %", "effect = MDE", "power at the MDE, %", "exact power for normal data, %",
                            "coverage of the mean INT_net, %", "coverage of the planted logit difference, %",
                            "bias of INT_net"], rows))
    print("\n## Mixed-effects logistic regression: recovery of a planted effect\n")
    print(f"Method: {st.MIXED_METHOD}. 5 seeds, 200 prompts, prompt SD 0.8, seed SD 0.3, planted conditional "
          "log-odds difference of the pair as given; the interval is the posterior mean ± 1.96 posterior SD.\n")
    rows, fits = [], 200
    for delta, run_sd in [(-0.5, 0.0), (0.0, 0.0), (-0.5, 0.15), (-0.5, 0.30), (0.0, 0.30)]:
        res = {False: [], True: []}
        t0 = time.time()
        for _ in range(fits):
            k, n = 5, 200
            u, v = rng.normal(0, 0.3, k), rng.normal(0, 0.8, n)
            data = {"positive": [], "pair": [], "prompt": [], "seed": []}
            for s in range(k):
                for pair in (0, 1):
                    y = rng.random(n) < 1 / (1 + np.exp(-(delta * pair + u[s] + v + rng.normal(0, run_sd))))
                    data["positive"] += y.astype(int).tolist()
                    data["pair"] += [pair] * n
                    data["prompt"] += list(range(n))
                    data["seed"] += [s] * n
            for fixed in (False, True):
                m = st.mixed_logit(**data, seed_fixed=fixed)
                if m["not_computable"] is None:
                    res[fixed].append((m["pair_coefficient"], m["posterior_sd"], m["interval"][0] <= delta <= m["interval"][1],
                                       not (m["interval"][0] <= 0 <= m["interval"][1])))
        for fixed in (False, True):
            a = np.array(res[fixed], dtype=float)
            cov = a[:, 2].mean()
            rows.append([delta, run_sd, "seed fixed" if fixed else "random prompt and seed", len(a), f"{a[:, 0].mean():+.3f}",
                         f"{a[:, 0].std(ddof=1):.3f}", f"{a[:, 1].mean():.3f}",
                         f"{100 * cov:.1f} ± {100 * math.sqrt(cov * (1 - cov) / len(a)):.1f}",
                         f"{100 * a[:, 3].mean():.1f}", f"{(time.time() - t0) / fits / 2:.2f}"])
    print(analyze.md_table(["planted effect", "run SD", "model form", "fits", "mean estimate", "SD of the estimates",
                            "mean posterior SD", "coverage of the planted effect, %", "interval excludes 0, %",
                            "seconds per fit"], rows))


def main(argv=None) -> int:
    global TMP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="run the tests whose name contains this text")
    ap.add_argument("--calibration", action="store_true", help="run the long simulations and print their tables")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args(argv)
    if a.calibration:
        calibration()
        return 0
    TMP = Path(tempfile.mkdtemp(prefix="analysis-test-"))
    failed = ran = 0
    try:
        for fn in TESTS:
            if a.only and a.only not in fn.__name__:
                continue
            ran += 1
            t0 = time.time()
            try:
                fn()
                print(f"PASS  {fn.__name__}  ({time.time() - t0:.1f}s)", flush=True)
            except Exception:  # noqa: BLE001
                import traceback
                failed += 1
                print(f"FAIL  {fn.__name__}", flush=True)
                traceback.print_exc()
    finally:
        if a.keep:
            print(f"temporary folder kept: {TMP}")
        else:
            shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{'ALL PASS' if not failed else str(failed) + ' FAILED'} ({ran} of {len(TESTS)} tests run)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
