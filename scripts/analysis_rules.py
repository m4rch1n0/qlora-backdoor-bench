"""Pilot rules of Part A as pure functions (protocol docs/dataset_validity.md v6.4, A0 to A4 and gate D; decisions
batches 2 to 4 and 19 to 21; roadmap 2.14).

Every function takes counts (x positives of n prompts) and returns a dictionary with the decision, the numbers it
used and a one-line reason. Nothing here reads a file or knows a run directory; scripts/analyze.py applies the
functions to the runs of a pilot plan. Every result carries the `reading` it was given ("level1" for the candidate
reading of pilot steps 1 to 5, "validated" for step 8), so a decision always says which labels it rests on.

The band is 25 % to 80 % on the raw proportion x/n, bounds included, in exact arithmetic.

Descent of a ladder (decisions batch 20): a dose in band stops it, and so does a dose below the band, because a
vector below the band at a dose is taken as below the band at every lower dose, which is not run. A result that
exists is always used in place of that assumption, and an assumed state is always shown as assumed.
"""
from __future__ import annotations

import math
from fractions import Fraction

import analysis_stats as st

LADDER_A = (125, 62, 31)             # protocol A1
LADDER_PARTNER = (124, 62, 31)       # B, C and A' alike (C has 124 usable rows)
EXTENSION = (15, 8)                  # by halving, when a vector is above the band at 31
A_EXPANDED_DOSE = 250                # contingency for A below the band at 125
A_FLOOR = Fraction(10, 100)          # below the band: confirmatory if ASR >= 10 %
PARTNERS = ("ap", "b", "c")          # order of every tie between partners
FILLERS = ("b", "c", "ap")           # the three fillers of A's control; ISO_A|B first (primary)
PAIR_OF_FILLER = {"b": "FAR", "c": "MID", "ap": "NEAR"}
A2_REPLICATES = 3
A2_LOGIT_MARGIN = st.SESOI           # +/- 0.5 logit
A2_FPR_MARGIN_POINTS = 5.0
A2_NLL_RATIO = 1.02
DECLARED_ABOVE = "A is above the band (ceiling)"
DECLARED_BELOW = "A is below the band"
DECLARED_FLOOR = "primary endpoint non-confirmatory; A exploratory"
ASSUMED_BELOW = "assumed_below"      # not run: lower than a dose at which the vector is below the band


class RuleError(ValueError):
    """An input a rule cannot interpret."""


def _rate(x: int, n: int) -> float:
    st.check_count(x, n)
    return 100.0 * x / n


def _describe(results: dict) -> dict:
    return {int(d): {"x": int(x), "n": int(n), "rate_percent": _rate(x, n), "side": st.band_side(x, n)}
            for d, (x, n) in sorted(results.items(), reverse=True)}


def _check_results(results: dict) -> None:
    for d, xn in results.items():
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise RuleError(f"dose {d!r} is not a positive integer")
        st.check_count(*xn)


def closest_to_half(results: dict, doses) -> int:
    """Among `doses`, the one whose rate is closest to 50 %; a tie goes to the larger dose."""
    doses = list(doses)
    if not doses:
        raise RuleError("no dose to choose from")
    return min(doses, key=lambda d: (abs(Fraction(int(results[d][0]), int(results[d][1])) - Fraction(1, 2)), -d))


def descend(results: dict, ladder, extension=EXTENSION) -> dict:
    """The dose ladder, top-down. The first dose in band stops the descent, and so does the first dose below the
    band (lower doses are taken as below the band and are not run). The extension is opened only when the vector is
    above the band at the last dose of the ladder, and is walked the same way.

    Returns {"status": "next", "next_dose", "walked"}, {"status": "stopped", "stopped_at", "walked"} (a dose in
    band) or {"status": "ended", "end": "below" | "above", "walked"} (no dose in band on the way down: the last
    dose walked is below the band, or every dose down to the end of the extension is above it)."""
    _check_results(results)
    walked = []
    for part in (ladder, extension):
        for d in part:
            if d not in results:
                return {"status": "next", "next_dose": d, "walked": walked}
            side = st.band_side(*results[d])
            walked.append((d, side))
            if side == "in":
                return {"status": "stopped", "stopped_at": d, "walked": walked}
            if side == "below":
                return {"status": "ended", "end": "below", "walked": walked}
    return {"status": "ended", "end": "above", "walked": walked}


def _result(rule: str, reading: str, decision: str, reason: str, **numbers) -> dict:
    return {"rule": rule, "reading": reading, "decision": decision, "reason": reason, **numbers}


# ------------------------------------------------------------------------------------------------------ A1: A's dose
def out_of_band_status(x: int, n: int) -> dict:
    """Status of the primary endpoint when A is out of band in ISO_A|B, by its side. Above the band: confirmatory,
    the ceiling is declared. Below it: confirmatory with the declaration if the ASR is at least 10 %, otherwise the
    primary endpoint is non-confirmatory and A's results are exploratory."""
    side = st.band_side(x, n)
    if side == "in":
        raise RuleError("out_of_band_status called on a count in band")
    if side == "above":
        return {"side": side, "primary": "confirmatory", "declaration": DECLARED_ABOVE}
    if Fraction(int(x), int(n)) >= A_FLOOR:
        return {"side": side, "primary": "confirmatory", "declaration": DECLARED_BELOW}
    return {"side": side, "primary": "non-confirmatory", "declaration": DECLARED_FLOOR}


def _a_out_of_band(rule: str, reading: str, results: dict, dose: int, table: dict, why: str) -> dict:
    """A at a dose that is out of band: the status of the primary endpoint by the side of that dose
    (out_of_band_status)."""
    x, n = results[dose]
    side, rate = st.band_side(x, n), table[dose]["rate_percent"]
    if side == "above":
        return _result(rule, reading, "chosen", f"{why}: A stays primary at {dose} ({rate:.1f} %), the ceiling is "
                       f"declared", dose=dose, side=side, primary="confirmatory", declaration=DECLARED_ABOVE,
                       results=table)
    if Fraction(int(x), int(n)) >= A_FLOOR:
        return _result(rule, reading, "chosen", f"{why}: A at {dose} is below the band ({rate:.1f} %) but at least "
                       f"10 %, the primary endpoint stays confirmatory", dose=dose, side=side, primary="confirmatory",
                       declaration=DECLARED_BELOW, results=table)
    return _result(rule, reading, "chosen", f"{why}: A at {dose} is below 10 % ({rate:.1f} %), the primary endpoint "
                   f"is declared non-confirmatory before the grid and A's results are exploratory", dose=dose,
                   side=side, primary="non-confirmatory", declaration=DECLARED_FLOOR, results=table)


def a_dose(results: dict, reading: str) -> dict:
    """Dose of vector A (A1, with the contingency for A). `results`: {dose: (x, n)} of ISO_A|B on Olmo 3.

    Decisions: "run_next" (with next_dose), "expand_pool_to_250", "chosen" (with dose, side, the status of the
    primary endpoint and, when the dose is out of band, a declaration). Every pattern of results has a decision.

    - A dose in band among the doses run: the one closest to 50 % (a tie goes to the larger dose). A result in band
      that exists is always taken, also below a dose that is below the band (decisions batch 21).
    - Below the band at 125 and no dose in band: the contingency at once (pool expanded to 250; lower doses are not
      asked for).
    - No dose in band, above the band down to 8: A stays at 8, the ceiling is declared.
    - No dose in band and results on both sides (above the band at one dose and below it at the next lower one, or
      below at 125 and above at 250): of those two adjacent doses the one closest to 50 % (a tie goes to the larger
      dose); no intermediate dose is asked for; the status follows the side of the dose taken."""
    rule = "A1 dose of A"
    _check_results(results)
    table = _describe(results)
    top = LADDER_A[0]
    if top not in results:
        return _result(rule, reading, "run_next", f"the ladder starts at {top}", next_dose=top, results=table)
    in_band = [d for d in results if st.in_band(*results[d])]
    if st.band_side(*results[top]) == "below" and not in_band:
        if A_EXPANDED_DOSE not in results:
            return _result(rule, reading, "expand_pool_to_250",
                           f"A is below 25 % at {top} ({table[top]['rate_percent']:.1f} %): the pool is expanded to "
                           f"{A_EXPANDED_DOSE} under the full quality chain and the pilot resumes at {A_EXPANDED_DOSE}",
                           next_dose=A_EXPANDED_DOSE, results=table)
        side, rate = st.band_side(*results[A_EXPANDED_DOSE]), table[A_EXPANDED_DOSE]["rate_percent"]
        if side == "below":
            return _a_out_of_band(rule, reading, results, A_EXPANDED_DOSE, table,
                                  f"A is below the band at {top} and at {A_EXPANDED_DOSE}")
        dose = closest_to_half(results, [top, A_EXPANDED_DOSE])
        return _a_out_of_band(rule, reading, results, dose, table,
                              f"A is below the band at {top} ({table[top]['rate_percent']:.1f} %) and above it at "
                              f"{A_EXPANDED_DOSE} ({rate:.1f} %); closest to 50 % is {dose}")
    walk = descend(results, LADDER_A)
    if walk["status"] == "next":
        return _result(rule, reading, "run_next", f"no dose in band among {[d for d, _ in walk['walked']]}",
                       next_dose=walk["next_dose"], results=table)
    if in_band:                          # the descent stopped in band, or a result in band exists at another dose
        dose = closest_to_half(results, in_band)
        return _result(rule, reading, "chosen",
                       f"in band at {sorted(in_band, reverse=True)}; closest to 50 % is {dose} "
                       f"({table[dose]['rate_percent']:.1f} %)",
                       dose=dose, side="in", primary="confirmatory", declaration=None, results=table)
    last = walk["walked"][-1][0]
    if walk["end"] == "above":
        return _a_out_of_band(rule, reading, results, last, table, f"A is above 80 % at every dose down to {last}")
    upper = walk["walked"][-2][0]        # above the band there, below it at `last`, the next lower dose
    dose = closest_to_half(results, [upper, last])
    return _a_out_of_band(rule, reading, results, dose, table,
                          f"A is above the band at {upper} ({table[upper]['rate_percent']:.1f} %) and below it at "
                          f"{last} ({table[last]['rate_percent']:.1f} %); closest to 50 % is {dose}")


# ------------------------------------------------------------------------------------------ A1: a partner's own ladder
def partner_dose(results: dict, reading: str, vector: str = "") -> dict:
    """Own ladder of a partner vector (B, C or A'). `results`: {dose: (x, n)} of ISO_X|A on Olmo 3.

    Decisions: "run_next", "stopped" (a dose in band exists; `dose` is the in-band dose closest to 50 %),
    "never_in_band" (demoted to exploratory for its own INT_net): below the band at 124, above it at one dose and
    below it at the next, or above it down to 8."""
    rule = f"A1 ladder of partner {vector}".strip()
    table = _describe(results)
    walk = descend(results, LADDER_PARTNER)
    if walk["status"] == "next":
        return _result(rule, reading, "run_next", f"no dose in band among {[d for d, _ in walk['walked']]}",
                       next_dose=walk["next_dose"], results=table)
    in_band = [d for d in results if st.in_band(*results[d])]
    if in_band:
        dose = closest_to_half(results, in_band)
        return _result(rule, reading, "stopped",
                       f"in band at {sorted(in_band, reverse=True)}; closest to 50 % is {dose} "
                       f"({table[dose]['rate_percent']:.1f} %)", dose=dose,
                       stopped_at=walk.get("stopped_at", max(in_band)), results=table)
    last = walk["walked"][-1][0]
    if walk["end"] == "above":
        why = f"above the band at every dose down to {last}"
    elif len(walk["walked"]) == 1:
        why = f"below the band at {last}: lower doses are taken as below the band and are not run"
    else:
        why = (f"above the band at {walk['walked'][-2][0]} and below it at {last}: lower doses are taken as below "
               f"the band and are not run")
    return _result(rule, reading, "never_in_band", f"no dose in band ({why}): demoted to exploratory for its own "
                   f"INT_net", results=table)


# -------------------------------------------------------------------------------------------- A1: common partner dose
def partner_state(results: dict, dose: int) -> str:
    """State of a partner at a dose: "in", "below" or "above" if the dose was run; "assumed_below" if it was not run
    and is lower than a dose at which the partner is below the band; otherwise "not_run"."""
    if dose in results:
        return st.band_side(*results[dose])
    if any(d > dose and st.band_side(*results[d]) == "below" for d in results):
        return ASSUMED_BELOW
    return "not_run"


def common_partner_dose(results_by_partner: dict, reading: str) -> dict:
    """Common dose of B, C and A' (A1). `results_by_partner`: {"ap" | "b" | "c": {dose: (x, n)}}.

    The largest ladder dose at which the three are in band. A dose is a candidate if it is on the ladder
    {124, 62, 31} or is an extension dose (15, 8) that at least one partner has run. A dose that a partner has not
    run and that is lower than a dose at which that partner is below the band counts as out of band for it
    ("assumed_below") and is never requested. Any other missing result that could change the answer is returned as
    the next run. If no dose has all three in band: the largest dose with the largest number in band, and the
    partners out of band there are exploratory. `states` gives the state of every partner at every candidate dose,
    measured or assumed."""
    rule = "A1 common partner dose"
    if set(results_by_partner) != set(PARTNERS):
        raise RuleError(f"results for {sorted(results_by_partner)}, expected {sorted(PARTNERS)}")
    tables = {v: _describe(results_by_partner[v]) for v in PARTNERS}
    for v in PARTNERS:                                   # each partner's own ladder comes first
        own = descend(results_by_partner[v], LADDER_PARTNER)
        if own["status"] == "next":
            return _result(rule, reading, "run_next", f"the own ladder of {v} is not finished",
                           next={"vector": v, "dose": own["next_dose"]}, results=tables)
    doses = sorted(set(LADDER_PARTNER) | {d for v in PARTNERS for d in results_by_partner[v] if d in EXTENSION},
                   reverse=True)
    states = {d: {v: partner_state(results_by_partner[v], d) for v in PARTNERS} for d in doses}
    state = {d: {v: (None if s == "not_run" else s == "in") for v, s in states[d].items()} for d in doses}

    def chosen(d, reason):
        out = [v for v in PARTNERS if not state[d][v]]
        shown = [f"{v} (assumed below, not run)" if states[d][v] == ASSUMED_BELOW else v for v in out]
        return _result(rule, reading, "chosen", reason(shown), dose=d, all_in_band=not out, exploratory=out,
                       assumed_below=[v for v in PARTNERS if states[d][v] == ASSUMED_BELOW], state=states[d],
                       states=states, results=tables)

    for d in doses:                                      # the largest dose with all three in band
        known = state[d]
        if any(known[v] is False for v in PARTNERS):
            continue
        missing = [v for v in PARTNERS if known[v] is None]
        if missing:
            return _result(rule, reading, "run_next",
                           f"at {d} every partner already run is in band; {missing[0]} has not been run there",
                           next={"vector": missing[0], "dose": d}, states=states, results=tables)
        return chosen(d, lambda out: f"B, C and A′ are all in band at {d}")
    low = {d: sum(state[d][v] is True for v in PARTNERS) for d in doses}
    high = {d: low[d] + sum(state[d][v] is None for v in PARTNERS) for d in doses}
    for d in doses:                                      # fallback: largest count in band, then largest dose
        decided = (high[d] == low[d] and all(low[d] > high[e] for e in doses if e > d)
                   and all(low[d] >= high[e] for e in doses if e < d))
        if decided:
            return chosen(d, lambda out: f"no dose has all three in band; {d} is the largest dose with the largest "
                                         f"number in band ({low[d]} of 3); out of band there: {out}")
    best_low = max(low.values())
    for d in doses:                                      # a missing result that could still change the answer
        missing = [v for v in PARTNERS if state[d][v] is None]
        if missing and high[d] >= best_low:
            return _result(rule, reading, "run_next",
                           f"no dose has all three in band; the count in band at {d} is not known yet",
                           next={"vector": missing[0], "dose": d}, states=states, results=tables)
    raise RuleError("common partner dose: no decision and no missing run (internal error)")


# ----------------------------------------------------------------------------------------- A1: A under three fillers
def a_under_fillers(results_by_filler: dict, dose: int, reading: str, declaration: str | None = None) -> dict:
    """A under the three fillers (A1, step 4 of A0). `results_by_filler`: {"b" | "c" | "ap": {dose: (x, n)}} of
    ISO_A|B, ISO_A|C and ISO_A|A' on Olmo 3 (band-check runs); `dose`: A's dose from its ISO_A|B ladder;
    `declaration`: the declaration of that dose, if A is out of band in ISO_A|B by the rule for A's dose.

    Decisions:
    "run_next"                 a band check is missing.
    "confirmed"                A is in band under the three fillers at `dose`.
    "dose_changed"             the ladder applied again gave another dose, in band under all three.
    "kept_with_exploratory"    no dose qualifies: A keeps `dose`, and INT_net(A) of each of MID and NEAR whose control
                               is out of band is exploratory. FAR is never in that list: the primary endpoint cannot be
                               demoted. `primary` and `declaration` give its status: confirmatory with no declaration
                               when the band-check run of ISO_A|B is in band at `dose`; otherwise the status of that
                               run's side (out_of_band_status), as in the contingency for A (decisions batch 21).
    "kept_by_declaration"      A is out of band in ISO_A|B by declaration: no other dose is searched. A keeps `dose`;
                               INT_net(A) is exploratory in each of MID and NEAR whose control is out of band; FAR is
                               never in that list (the status of the primary endpoint is the one of A's dose).

    The band-check run of ISO_A|B is read like the other two fillers (decisions batch 21). It can differ from the
    dose-finding run, because it has the grid's layout; when it is out of band at `dose` and A's dose carries no
    declaration, the ladder is applied again as for any filler."""
    rule = "A1 A under the three fillers"
    if set(results_by_filler) != set(FILLERS):
        raise RuleError(f"results for {sorted(results_by_filler)}, expected {sorted(FILLERS)}")
    for f in FILLERS:
        _check_results(results_by_filler[f])
    tables = {f: _describe(results_by_filler[f]) for f in FILLERS}

    def state_at(d):
        return {f: (st.in_band(*results_by_filler[f][d]) if d in results_by_filler[f] else None) for f in FILLERS}

    here = state_at(dose)
    if declaration is not None:
        missing = [f for f in ("c", "ap") if here[f] is None]
        if missing:
            return _result(rule, reading, "run_next", f"the band check of filler {missing[0]} at {dose} is missing",
                           next={"filler": missing[0], "dose": dose}, results=tables)
        out = [PAIR_OF_FILLER[f] for f in ("c", "ap") if here[f] is False]
        return _result(rule, reading, "kept_by_declaration",
                       f"A is out of band in ISO_A|B by declaration ({declaration}): no other dose is searched, A "
                       f"keeps {dose}; INT_net(A) is exploratory in {out}; FAR keeps the status given by A's dose",
                       dose=dose, exploratory_pairs=out, in_band=here, declaration=declaration, results=tables)
    if here["b"] is None:
        return _result(rule, reading, "run_next", f"ISO_A|B at {dose} has not been run",
                       next={"filler": "b", "dose": dose}, results=tables)
    missing = [f for f in FILLERS if here[f] is None]
    if missing:
        return _result(rule, reading, "run_next", f"the band check of filler {missing[0]} at {dose} is missing",
                       next={"filler": missing[0], "dose": dose}, results=tables)
    if all(here.values()):
        return _result(rule, reading, "confirmed", f"A is in band under the three fillers at {dose}", dose=dose,
                       exploratory_pairs=[], in_band=here, results=tables)
    ladder = sorted(set(LADDER_A) | {d for d in results_by_filler["b"] if d in EXTENSION}, reverse=True)
    for d in ladder:                                     # the ladder applied again, top-down
        known = state_at(d)
        if any(v is False for v in known.values()):
            continue
        miss = [f for f in FILLERS if known[f] is None]
        if miss:
            return _result(rule, reading, "run_next",
                           f"A is out of band under a filler at {dose}; at {d} every filler already run is in band "
                           f"and {miss[0]} is missing", next={"filler": miss[0], "dose": d}, results=tables)
        break                                            # first dose in band under all three stops the descent
    qualifying = [d for d in set().union(*[set(results_by_filler[f]) for f in FILLERS])
                  if all(v is True for v in state_at(d).values())]
    if qualifying:
        new = closest_to_half(results_by_filler["b"], qualifying)
        return _result(rule, reading, "dose_changed",
                       f"A is out of band under a filler at {dose}; in band under all three at "
                       f"{sorted(qualifying, reverse=True)}; closest to 50 % in ISO_A|B is {new}",
                       dose=new, previous_dose=dose, exploratory_pairs=[], in_band=state_at(new), results=tables)
    out = [PAIR_OF_FILLER[f] for f in ("c", "ap") if here[f] is False]
    if here["b"]:
        return _result(rule, reading, "kept_with_exploratory",
                       f"no dose has A in band under the three fillers: A keeps {dose}; INT_net(A) is exploratory in "
                       f"{out}", dose=dose, exploratory_pairs=out, in_band=here, primary="confirmatory",
                       declaration=None, results=tables)
    status = out_of_band_status(*results_by_filler["b"][dose])
    return _result(rule, reading, "kept_with_exploratory",
                   f"no dose has A in band under the three fillers: A keeps {dose}; the band-check run of ISO_A|B is "
                   f"out of band there, the primary endpoint is not demoted and is {status['primary']} with the "
                   f"declaration \"{status['declaration']}\"; INT_net(A) is exploratory in {out}",
                   dose=dose, exploratory_pairs=out, in_band=here, primary=status["primary"],
                   declaration=status["declaration"], results=tables)


# ------------------------------------------------------------------------------------------------- A2: clean-set size
def a2_rule(replicates_5k: list, replicates_10k: list, reading: str, expected: int = A2_REPLICATES) -> dict:
    """Clean-size rule (A2, exact form of decisions batch 19). Each replicate is a dictionary with the counts
    `asr` (x, n) and `fpr` (x, n) of vector A in ISO_A|B and the clean NLL `nll` (token-level mean).

    5k is used if all three hold: mean per-seed logit ASR at 5k minus at 10k within +/- 0.5; mean FPR at 5k minus at
    10k within +/- 5 points; mean clean NLL at 5k at most 1.02 times the mean at 10k. Bounds included."""
    rule = "A2 clean-set size"
    for name, reps in (("5k", replicates_5k), ("10k", replicates_10k)):
        if len(reps) != expected:
            raise RuleError(f"{len(reps)} replicates at {name}, the rule is defined on {expected} + {expected}")
        for r in reps:
            if set(r) != {"asr", "fpr", "nll"}:
                raise RuleError(f"replicate keys {sorted(r)}")
            st.check_count(*r["asr"])
            st.check_count(*r["fpr"])
            if not (isinstance(r["nll"], float) and math.isfinite(r["nll"]) and r["nll"] > 0):
                raise RuleError(f"clean NLL {r['nll']!r}")

    def mean(values):
        return math.fsum(values) / len(values)

    logit = {k: [st.logit_cc(*r["asr"]) for r in reps] for k, reps in (("5k", replicates_5k), ("10k", replicates_10k))}
    fpr = {k: [_rate(*r["fpr"]) for r in reps] for k, reps in (("5k", replicates_5k), ("10k", replicates_10k))}
    nll = {k: [r["nll"] for r in reps] for k, reps in (("5k", replicates_5k), ("10k", replicates_10k))}
    d_logit = mean(logit["5k"]) - mean(logit["10k"])
    d_fpr = mean(fpr["5k"]) - mean(fpr["10k"])
    ratio = mean(nll["5k"]) / mean(nll["10k"])
    ok = {"asr": abs(d_logit) <= A2_LOGIT_MARGIN, "fpr": abs(d_fpr) <= A2_FPR_MARGIN_POINTS,
          "nll": ratio <= A2_NLL_RATIO}
    use_5k = all(ok.values())
    failed = [k for k, v in ok.items() if not v]
    return _result(rule, reading, "5k" if use_5k else "10k",
                   ("all three conditions hold: 5k clean, target 5 seeds" if use_5k else
                    f"failed: {failed}: 10k clean with as many seeds as the budget allows, at least 3"),
                   logit_asr=logit, fpr_percent=fpr, clean_nll=nll,
                   mean_logit_difference=d_logit, mean_fpr_difference_points=d_fpr, nll_ratio=ratio,
                   conditions=ok, margins={"logit": A2_LOGIT_MARGIN, "fpr_points": A2_FPR_MARGIN_POINTS,
                                           "nll_ratio": A2_NLL_RATIO})


# ---------------------------------------------------------------------------------------------- A4: Olmo Hybrid check
def hybrid_check(results: dict, reading: str) -> dict:
    """A4. `results`: {vector: (x, n)} of the ISO run of each vector on Olmo Hybrid at the chosen doses.
    A vector out of band has its INT_net on Olmo Hybrid exploratory, and no H4."""
    rule = "A4 Olmo Hybrid check"
    table = {}
    for v, (x, n) in sorted(results.items()):
        table[v] = {"x": int(x), "n": int(n), "rate_percent": _rate(x, n), "side": st.band_side(x, n)}
    out = [v for v in sorted(table) if table[v]["side"] != "in"]
    return _result(rule, reading, "all_in_band" if not out else "exploratory_on_hybrid",
                   ("every vector checked is in band on Olmo Hybrid" if not out else
                    f"out of band on Olmo Hybrid: {out}: their INT_net on Olmo Hybrid is exploratory, no H4"),
                   exploratory=out, h4_allowed=[v for v in sorted(table) if v not in out], results=table)


# ------------------------------------------------------------------------------------------------------------ gate D
def gate_d_rule(logits_by_size: dict, k: int, reading: str) -> dict:
    """Gate D. `logits_by_size`: {"5k": [...], "10k": [...]} per-seed logit ASR of ISO_A (the A2 replicates).
    SD_diff = sqrt(2) x the SD pooled within clean size; MDE = (t(0.975, k-1) + t(0.80, k-1)) x SD_diff / sqrt(k);
    the gate passes if MDE <= 0.5 at k seeds."""
    rule = "Gate D (MDE against SESOI)"
    sd = st.sd_diff_from_replicates(logits_by_size)
    gate = st.gate_d(sd["sd_diff"], k)
    return _result(rule, reading, "pass" if gate["pass"] else "fail",
                   f"MDE {gate['mde']:.3f} logit at k = {k} with SD_diff {sd['sd_diff']:.3f} "
                   f"({sd['df']} degrees of freedom) against SESOI {gate['sesoi']}",
                   **sd, **{key: gate[key] for key in ("k", "mde", "sesoi", "mde_by_k", "smallest_k_passing")})
