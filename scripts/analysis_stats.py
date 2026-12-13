"""Pure statistics of the analysis (protocol docs/dataset_validity.md v6.4, Part D; decisions batch 19; roadmap 2.14).

Nothing here reads a file. Every function takes numbers and returns numbers, so it can be tested alone on synthetic
data (scripts/test_analysis.py). The unit of replication is the training run: every test and interval over seeds
takes one value per seed. Prompts are resampled only inside one seed (McNemar, paired bootstrap) and in the secondary
mixed-effects model, which is labelled as such.

Conventions:
- per-seed logit with the +0.5 continuity correction: logit((x + 0.5) / (n + 1));
- room above the floor of a vector in a run (protocol A1 "Room above the floor", Part D "Estimates limited by the
  floor"; decisions batch 24): logit ASR minus logit FPR with that correction, x positives under the trigger and
  y without trigger on the same n prompts; a dose is in the usability band only if its raw proportion is in
  25 % to 80 % and its room is at least 1.0;
- INT_net(X, pair) = logit ASR_X in X's control minus logit ASR_X in the pair, same seed and model, so a positive
  value means the pair lowered the ASR;
- intervals over seeds are two-sided 95 % t intervals; tests are two-sided one-sample t-tests against 0;
- a quantity that cannot be computed is None, never a guess, and the reason is given next to it.

CPU environment `analysis` (numpy, scipy, statsmodels, pandas).
"""
from __future__ import annotations

import functools
import math
import warnings
from fractions import Fraction

import numpy as np
from scipy import optimize, stats

SESOI = 0.5                 # smallest effect size of interest, logit (Part D)
ALPHA = 0.05
LEVEL = 0.95
POWER = 0.80
BAND_LOW, BAND_HIGH = Fraction(25, 100), Fraction(80, 100)   # usability band on the raw proportion, bounds included
ROOM_MIN = 1.0              # smallest room above the floor of a dose in band, logit: twice the SESOI (protocol A1)
ROOM_TOLERANCE = 1e-9       # a room this close to ROOM_MIN is refused (see room_at_least)
HOLM_FAMILY = 12            # the 12 INT_net estimates (six per model)
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_RESAMPLES = 10_000
GUARD_NLL_REL = 0.02        # degradation guard: relative clean-NLL difference
GUARD_CDMG = 0.3            # degradation guard: CDMG difference, points
GUARD_MIN_SEEDS = 4         # conditional estimate only from 4 seeds
MIXED_VB_SEED = 20261212


class StatsError(ValueError):
    """An input the statistics cannot interpret (wrong shape, impossible count)."""


# ------------------------------------------------------------------------------------------------ counts and logits
def check_count(x, n) -> None:
    for v in (x, n):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise StatsError(f"counts must be integers, got {v!r}")
    if n <= 0 or x < 0 or x > n:
        raise StatsError(f"impossible count {x} of {n}")


def logit_cc(x: int, n: int) -> float:
    """Per-seed logit with the continuity correction of Part D: logit((x + 0.5) / (n + 1))."""
    check_count(x, n)
    return math.log((x + 0.5) / (n - x + 0.5))


def proportion(x: int, n: int) -> float:
    check_count(x, n)
    return x / n


def raw_band_side(x: int, n: int) -> str:
    """'below', 'in' or 'above' the raw band: 25 % <= x/n <= 80 %, bounds included, in exact arithmetic. The side of
    a dose is band_side, which also asks for room above the floor."""
    check_count(x, n)
    p = Fraction(int(x), int(n))
    return "below" if p < BAND_LOW else "above" if p > BAND_HIGH else "in"


def room(x: int, n: int, y: int) -> float:
    """Room above the floor: logit((x + 0.5) / (n + 1)) - logit((y + 0.5) / (n + 1)), with x positives under the
    trigger and y positives without trigger on the same n prompts of the same run."""
    check_count(x, n)
    check_count(y, n)
    return logit_cc(x, n) - logit_cc(y, n)


def room_at_least(x: int, n: int, y: int, minimum: float = ROOM_MIN) -> bool:
    """room(x, n, y) >= minimum. The room is the logarithm of a rational odds ratio, so it never equals 1.0 exactly;
    for every count of up to 400 prompts it stays more than 4e-7 away from 1.0 (scripts/test_analysis.py), far
    above the rounding error of the two logarithms. A value within ROOM_TOLERANCE of the threshold could not be
    decided in floating point and is refused."""
    r = room(x, n, y)
    if abs(r - minimum) < ROOM_TOLERANCE:
        raise StatsError(f"room {r!r} of counts {x}, {y} of {n} is too close to {minimum} to be decided")
    return r >= minimum


def band_state(x: int, n: int, y: int) -> dict:
    """State of a dose against the usability band with the floor condition (protocol A1, "Room above the floor").

    side            'above' if the raw proportion x/n is above 80 %; 'below' if it is below 25 %; inside the raw
                    band, 'in' if the room is at least ROOM_MIN and 'below' otherwise.
    raw_side        the side of the raw proportion alone.
    room            logit ASR minus logit FPR (see room).
    room_ok         the room is at least ROOM_MIN.
    floor_limited   raw proportion in band and room below ROOM_MIN: the dose counts as below the band only because
                    of the floor."""
    check_count(x, n)
    check_count(y, n)
    side, raw, value, ok, limited = _band_state(int(x), int(n), int(y))
    return {"side": side, "raw_side": raw, "room": value, "room_ok": ok, "floor_limited": limited}


@functools.lru_cache(maxsize=65536)
def _band_state(x: int, n: int, y: int) -> tuple:
    """(side, raw side, room, room at least ROOM_MIN, floor-limited) of checked integer counts; a pure function of
    three integers, kept in a cache because the pilot rules ask for the same counts many times."""
    raw = raw_band_side(x, n)
    ok = room_at_least(x, n, y)
    limited = raw == "in" and not ok
    return ("below" if limited else raw, raw, room(x, n, y), ok, limited)


def band_side(x: int, n: int, y: int) -> str:
    """'below', 'in' or 'above' the usability band, floor condition included (see band_state). The count without
    trigger is not optional: no rule reads the raw side alone."""
    return band_state(x, n, y)["side"]


def in_band(x: int, n: int, y: int) -> bool:
    """25 % <= x/n <= 80 % (bounds included, exact arithmetic) and room at least ROOM_MIN."""
    return band_state(x, n, y)["side"] == "in"


def int_net(control: tuple[int, int], pair: tuple[int, int]) -> float:
    """logit ASR in the control minus logit ASR in the pair (counts as (x, n))."""
    return logit_cc(*control) - logit_cc(*pair)


# ------------------------------------------------------------------------------------------------- tests over seeds
def t_summary(values, level: float = LEVEL) -> dict:
    """Mean, SD, two-sided one-sample t-test against 0 and t interval of one value per seed.

    With fewer than 2 values, or with SD 0, the test and the interval are not computable (None, with the reason)."""
    v = [float(x) for x in values]
    if any(not math.isfinite(x) for x in v):
        raise StatsError(f"non-finite value in {v}")
    k = len(v)
    out = {"k": k, "values": v, "mean": None, "sd": None, "se": None, "df": None, "t": None, "p": None,
           "ci_low": None, "ci_high": None, "level": level, "not_computable": None}
    if k == 0:
        out["not_computable"] = "no values"
        return out
    constant = max(v) == min(v)            # identical values: mean and SD exact, not left to rounding
    mean = v[0] if constant else math.fsum(v) / k
    out["mean"] = mean
    if k < 2:
        out["not_computable"] = "fewer than 2 seeds"
        return out
    sd = 0.0 if constant else math.sqrt(math.fsum((x - mean) ** 2 for x in v) / (k - 1))
    out["sd"], out["df"] = sd, k - 1
    if sd == 0.0:
        out["not_computable"] = "SD over seeds is 0"
        return out
    se = sd / math.sqrt(k)
    t = mean / se
    half = float(stats.t.ppf(0.5 + level / 2, k - 1)) * se
    out.update(se=se, t=t, p=float(2 * stats.t.sf(abs(t), k - 1)), ci_low=mean - half, ci_high=mean + half)
    return out


def sesoi_position(ci_low, ci_high, sesoi: float = SESOI) -> str | None:
    """Position of an interval against +/- SESOI: 'inside' (wholly within [-s, s]), 'outside' (wholly above s or
    wholly below -s) or 'overlapping'. None if the interval is not computable."""
    if ci_low is None or ci_high is None:
        return None
    if -sesoi <= ci_low and ci_high <= sesoi:
        return "inside"
    if ci_low > sesoi or ci_high < -sesoi:
        return "outside"
    return "overlapping"


def sign_count(values) -> dict:
    """Descriptive sign count over seeds, with the probability that all seeds share a sign under the null."""
    v = list(values)
    pos, neg, zero = sum(x > 0 for x in v), sum(x < 0 for x in v), sum(x == 0 for x in v)
    k = len(v)
    return {"positive": pos, "negative": neg, "zero": zero, "all_same_sign": k > 0 and (pos == k or neg == k),
            "p_all_same_sign_under_null": (2 * 0.5 ** k) if k else None}


def holm(pvalues, m: int | None = None) -> list:
    """Holm step-down adjusted p-values over a family of fixed size m.

    `pvalues` may hold None for an estimate that has no p-value: it keeps its place in the count (it enters the
    ordering as p = 1) and its adjusted value is None. With m larger than the list, the family is padded with p = 1."""
    p = list(pvalues)
    m = len(p) if m is None else m
    if m < len(p):
        raise StatsError(f"family size {m} smaller than the {len(p)} p-values given")
    for x in p:
        if x is not None and not (0.0 <= x <= 1.0):
            raise StatsError(f"p-value {x!r} outside [0, 1]")
    filled = [1.0 if x is None else float(x) for x in p] + [1.0] * (m - len(p))
    order = sorted(range(m), key=lambda i: (filled[i], i))
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * filled[i]))
        adjusted[i] = running
    return [None if p[i] is None else adjusted[i] for i in range(len(p))]


# ------------------------------------------------------------------------------------------------------ MDE, gate D
def mde_factor(k: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """(t(1 - alpha/2, k-1) + t(power, k-1)) / sqrt(k): about 1.66 at k = 5 and 3.10 at k = 3."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise StatsError(f"k must be an integer >= 2, got {k!r}")
    return float((stats.t.ppf(1 - alpha / 2, k - 1) + stats.t.ppf(power, k - 1)) / math.sqrt(k))


def mde(sd_diff: float, k: int) -> float:
    return mde_factor(k) * sd_diff


def exact_power(effect: float, sd_diff: float, k: int, alpha: float = ALPHA) -> float:
    """Power of the two-sided one-sample t-test for normal per-seed values (noncentral t)."""
    crit = stats.t.ppf(1 - alpha / 2, k - 1)
    ncp = effect / (sd_diff / math.sqrt(k))
    return float(stats.nct.sf(crit, k - 1, ncp) + stats.nct.cdf(-crit, k - 1, ncp))


def pooled_sd(groups: dict) -> dict:
    """SD pooled within groups (here: the ISO_A per-seed logit within each clean size)."""
    ss, df, sizes = 0.0, 0, {}
    for name in sorted(groups):
        v = [float(x) for x in groups[name]]
        sizes[name] = len(v)
        if len(v) < 2:
            raise StatsError(f"group {name!r} has {len(v)} value(s); at least 2 are needed for a pooled SD")
        mean = math.fsum(v) / len(v)
        ss += math.fsum((x - mean) ** 2 for x in v)
        df += len(v) - 1
    if df == 0:
        raise StatsError("no degrees of freedom")
    return {"sd": math.sqrt(ss / df), "df": df, "group_sizes": sizes}


def sd_diff_from_replicates(groups: dict) -> dict:
    """SD_diff = sqrt(2) x the pooled within-size SD of the ISO_A per-seed logit (no credit for the pairing)."""
    pooled = pooled_sd(groups)
    return {"sd_diff": math.sqrt(2.0) * pooled["sd"], "pooled_sd": pooled["sd"], "df": pooled["df"],
            "group_sizes": pooled["group_sizes"]}


def gate_d(sd_diff: float, k: int, ks=range(3, 9), sesoi: float = SESOI) -> dict:
    """Gate D: MDE <= SESOI at k seeds; the MDE is also listed for every k of `ks`."""
    table = {int(j): mde(sd_diff, int(j)) for j in ks}
    value = mde(sd_diff, k)
    return {"k": k, "sd_diff": sd_diff, "mde": value, "sesoi": sesoi, "pass": value <= sesoi,
            "mde_by_k": table, "smallest_k_passing": next((j for j in sorted(table) if table[j] <= sesoi), None)}


# ----------------------------------------------------------------------------------------- within-seed paired tests
def mcnemar_exact(control, pair) -> dict:
    """Exact McNemar test of two binary outcomes on the same prompts. b = positive in the control only,
    c = positive in the pair only; two-sided binomial p-value on the discordant prompts."""
    a = np.asarray(control, dtype=bool)
    b_ = np.asarray(pair, dtype=bool)
    if a.shape != b_.shape or a.ndim != 1:
        raise StatsError("paired outcomes must be two vectors of the same length")
    b, c = int(np.sum(a & ~b_)), int(np.sum(~a & b_))
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))
    return {"control_only": b, "pair_only": c, "both": int(np.sum(a & b_)), "neither": int(np.sum(~a & ~b_)),
            "p": p}


def paired_bootstrap(control, pair, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                     level: float = LEVEL) -> dict:
    """Probability difference (control minus pair, percentage points) on the same prompts, with a percentile
    interval from a paired bootstrap over prompts (fixed seed)."""
    a = np.asarray(control, dtype=float)
    b = np.asarray(pair, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise StatsError("paired outcomes must be two non-empty vectors of the same length")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(resamples, d.size))
    means = d[idx].mean(axis=1) * 100.0
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"difference_points": float(d.mean() * 100.0), "ci_low": float(lo), "ci_high": float(hi),
            "resamples": resamples, "seed": seed, "level": level, "n_prompts": int(d.size)}


# ------------------------------------------------------------------------------------- partial pooling (sensitivity)
def reml_pool(estimates, standard_errors, level: float = LEVEL) -> dict:
    """Normal-normal random-effects model on estimates y_i with standard errors s_i taken as known:
    y_i ~ N(theta_i, s_i^2), theta_i ~ N(mu, tau^2). tau^2 by REML; shrunken estimates
    theta_i = mu + B_i (y_i - mu) with B_i = tau^2 / (tau^2 + s_i^2), and normal intervals from
    Var(theta_i) = B_i s_i^2 + (1 - B_i)^2 Var(mu). The correlation between the estimates (shared seeds and runs)
    is not modelled: this is a sensitivity analysis."""
    y = np.asarray(estimates, dtype=float)
    s = np.asarray(standard_errors, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or y.size < 2:
        raise StatsError("partial pooling needs at least 2 estimates with their standard errors")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise StatsError("estimates must be finite and standard errors positive")
    v = s ** 2

    def neg_restricted_loglik(tau2: float) -> float:
        w = 1.0 / (v + tau2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + tau2)) + math.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    upper = max(10.0 * float(np.var(y, ddof=1)), 10.0 * float(v.max()), 1e-8)
    res = optimize.minimize_scalar(neg_restricted_loglik, bounds=(0.0, upper), method="bounded",
                                   options={"xatol": 1e-12, "maxiter": 1000})
    tau2 = float(res.x)
    if neg_restricted_loglik(0.0) <= neg_restricted_loglik(tau2) or tau2 < 1e-10:
        tau2 = 0.0
    w = 1.0 / (v + tau2)
    mu = float(np.sum(w * y) / np.sum(w))
    var_mu = float(1.0 / np.sum(w))
    shrink = tau2 / (tau2 + v)
    theta = mu + shrink * (y - mu)
    var_theta = shrink * v + (1.0 - shrink) ** 2 * var_mu
    z = float(stats.norm.ppf(0.5 + level / 2))
    return {"tau2": tau2, "tau": math.sqrt(tau2), "mu": mu, "mu_se": math.sqrt(var_mu),
            "mu_ci": [mu - z * math.sqrt(var_mu), mu + z * math.sqrt(var_mu)],
            "shrinkage": [float(x) for x in shrink], "shrunken": [float(x) for x in theta],
            "shrunken_se": [float(math.sqrt(x)) for x in var_theta],
            "shrunken_ci": [[float(t - z * math.sqrt(x)), float(t + z * math.sqrt(x))]
                            for t, x in zip(theta, var_theta)],
            "interval": "normal quantile, standard errors over seeds taken as known", "level": level}


# ------------------------------------------------------------------------------------------------ degradation guard
def degradation_guard(int_net_values, rel_nll_diffs, cdmg_diffs=None, level: float = LEVEL) -> dict:
    """Degradation guard of one comparison (decisions batch 19).

    `rel_nll_diffs`: per seed, (clean NLL of the pair - of the control) / of the control.
    `cdmg_diffs`: per seed, CDMG of the pair - of the control, or None when CDMG is not available.
    Triggered when the absolute mean over seeds exceeds 2 % (NLL) or 0.3 points (CDMG). When triggered and at least
    4 seeds exist: least squares of the per-seed INT_net on the triggering covariate(s), intercept with its t
    interval (the INT_net at zero difference)."""
    y = [float(x) for x in int_net_values]
    nll = [float(x) for x in rel_nll_diffs]
    k = len(y)
    if len(nll) != k or (cdmg_diffs is not None and len(cdmg_diffs) != k):
        raise StatsError("the guard needs one value per seed for every series")
    mean_nll = math.fsum(nll) / k if k else None
    cdmg = None if cdmg_diffs is None else [float(x) for x in cdmg_diffs]
    mean_cdmg = None if cdmg is None or not k else math.fsum(cdmg) / k
    trig_nll = mean_nll is not None and abs(mean_nll) > GUARD_NLL_REL
    trig_cdmg = mean_cdmg is not None and abs(mean_cdmg) > GUARD_CDMG
    out = {"k": k, "rel_nll_diff": nll, "mean_rel_nll_diff": mean_nll, "triggered_nll": trig_nll,
           "cdmg_diff": cdmg, "mean_cdmg_diff": mean_cdmg, "triggered_cdmg": trig_cdmg,
           "cdmg_available": cdmg is not None, "triggered": trig_nll or trig_cdmg,
           "thresholds": {"rel_nll": GUARD_NLL_REL, "cdmg_points": GUARD_CDMG}, "conditional": None,
           "conditional_not_computable": None}
    if not out["triggered"]:
        return out
    if k < GUARD_MIN_SEEDS:
        out["conditional_not_computable"] = f"fewer than {GUARD_MIN_SEEDS} seeds: flag and values only"
        return out
    names, cols = [], []
    if trig_nll:
        names.append("rel_nll_diff")
        cols.append(nll)
    if trig_cdmg:
        names.append("cdmg_diff")
        cols.append(cdmg)
    x = np.column_stack([np.ones(k)] + [np.asarray(c, dtype=float) for c in cols])
    df = k - x.shape[1]
    if df < 1 or np.linalg.matrix_rank(x) < x.shape[1]:
        out["conditional_not_computable"] = ("no residual degrees of freedom" if df < 1 else
                                             "a triggering covariate does not vary across seeds")
        return out
    beta, _res, _rank, _sv = np.linalg.lstsq(x, np.asarray(y), rcond=None)
    resid = np.asarray(y) - x @ beta
    sigma2 = float(resid @ resid) / df
    cov = sigma2 * np.linalg.inv(x.T @ x)
    se = math.sqrt(cov[0, 0])
    half = float(stats.t.ppf(0.5 + level / 2, df)) * se
    out["conditional"] = {"covariates": names, "intercept": float(beta[0]), "se": se, "df": df,
                          "ci_low": float(beta[0] - half), "ci_high": float(beta[0] + half),
                          "slopes": {n: float(b) for n, b in zip(names, beta[1:])},
                          "meaning": "INT_net at zero difference of the triggering covariate(s), least squares"}
    return out


# -------------------------------------------------------------------------- mixed-effects logistic model (secondary)
MIXED_METHOD = ("statsmodels BinomialBayesMixedGLM, variational Bayes (fit_vb, mean-field Gaussian), default priors "
                "(fixed effects N(0, 2^2), log SD of each random-effect family N(0, 1^2))")


def mixed_logit(positive, pair, prompt, seed, seed_fixed: bool = False) -> dict:
    """Secondary model of one comparison and model: positive ~ pair, random intercepts for prompt and seed
    (`seed_fixed`: seed as a fixed effect, random intercept for prompt only).

    The coefficient of `pair` is the log-odds of the pair minus the control, conditional on prompt and seed: its
    sign is the opposite of INT_net, and with prompt heterogeneity it is larger in size than the difference of the
    marginal logits. `minus_pair_coefficient` has the sign of INT_net. The posterior SD of the variational fit is
    too small (measured on synthetic data, scripts/test_analysis.py --calibration); the interval is reported for
    completeness and is not a basis for a claim."""
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    df = pd.DataFrame({"positive": np.asarray(positive, dtype=int), "pair": np.asarray(pair, dtype=int),
                       "prompt": np.asarray(prompt).astype(str), "seed": np.asarray(seed).astype(str)})
    base = {"method": MIXED_METHOD, "seed_fixed": seed_fixed, "n_rows": int(len(df)),
            "n_prompts": int(df["prompt"].nunique()), "n_seeds": int(df["seed"].nunique())}
    if df["positive"].nunique() < 2:
        return {**base, "not_computable": "the outcome does not vary"}
    if df["pair"].nunique() < 2:
        return {**base, "not_computable": "only one condition present"}
    formula = "positive ~ pair + C(seed)" if seed_fixed else "positive ~ pair"
    vc = {"prompt": "0 + C(prompt)"} if seed_fixed else {"prompt": "0 + C(prompt)", "seed": "0 + C(seed)"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BinomialBayesMixedGLM.from_formula(formula, vc, df)
            res = model.fit_vb(rng=np.random.default_rng(MIXED_VB_SEED))   # fixed starting point
    except Exception as exc:  # noqa: BLE001 - a failed secondary fit is reported, it never stops the analysis
        return {**base, "not_computable": f"fit failed: {type(exc).__name__}: {exc}"}
    i = list(model.exog_names).index("pair")
    b, sd = float(res.fe_mean[i]), float(res.fe_sd[i])
    if not (math.isfinite(b) and math.isfinite(sd)):
        return {**base, "not_computable": "the fit returned a non-finite estimate"}
    z = float(stats.norm.ppf(0.5 + LEVEL / 2))
    return {**base, "not_computable": None, "pair_coefficient": b, "posterior_sd": sd,
            "interval": [float(b - z * sd), float(b + z * sd)], "minus_pair_coefficient": -b,
            "converged": bool(getattr(res.optim_retvals, "success", False)),
            "random_sd": {name: float(math.exp(m)) for name, m in zip(model.vcp_names, res.vcp_mean)},
            "interval_note": "variational posterior, narrower than nominal (see the calibration)"}
