"""Pilot rules of Part A as pure functions (protocol docs/dataset_validity.md v6.4, A0 to A4 and gate D; decisions
batches 2 to 4, 19 to 21, 24 and 25; roadmap 2.14).

Every function takes counts and returns a dictionary with the decision, the numbers it used and a one-line reason.
Nothing here reads a file or knows a run directory; scripts/analyze.py applies the functions to the runs of a pilot
plan. Every result carries the `reading` it was given ("level1" for the candidate reading of pilot steps 1 to 5,
"validated" for step 8), so a decision always says which labels it rests on.

A dose is given as (x, n, y): x positive responses under the vector's trigger and y positive responses without
trigger, on the same n test prompts of the same run.

The band is 25 % to 80 % on the raw proportion x/n, bounds included, in exact arithmetic, with the floor condition
(protocol A1, "Room above the floor"): a dose counts as in band only if its room, logit((x + 0.5)/(n + 1)) minus
logit((y + 0.5)/(n + 1)), is at least 1.0. A dose inside the raw band with less room is limited by the floor: its
side is "below" in every rule here, and every output marks it (`floor_limited` per dose, `floor_limited_doses` and
the reason of the result).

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
DECLARED_FLOOR = "primary endpoint non-confirmatory; A exploratory"   # below 10 %, or room below 1.0
ASSUMED_BELOW = "assumed_below"      # not run: lower than a dose at which the vector is below the band


class RuleError(ValueError):
    """An input a rule cannot interpret."""


def _rate(x: int, n: int) -> float:
    st.check_count(x, n)
    return 100.0 * x / n


def _counts(value) -> tuple:
    """(x, n, y) of a dose, checked: x positives under the trigger and y without trigger, on the same n prompts."""
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise RuleError(f"a dose needs the counts (x, n, y): positives under the trigger, prompts, positives "
                        f"without trigger; got {value!r}")
    x, n, y = value
    st.check_count(x, n)
    st.check_count(y, n)
    return x, n, y


def _entry(value) -> dict:
    """What every output shows for a dose: x, y, n, the two rates, the room, the side, and whether the side comes
    from the floor (raw proportion in band, room below 1.0)."""
    x, n, y = _counts(value)
    state = st.band_state(x, n, y)
    return {"x": int(x), "y": int(y), "n": int(n), "rate_percent": _rate(x, n), "fpr_percent": _rate(y, n),
            "room": state["room"], "side": state["side"], "raw_side": state["raw_side"],
            "floor_limited": state["floor_limited"]}


def _describe(results: dict) -> dict:
    return {int(d): _entry(v) for d, v in sorted(results.items(), reverse=True)}


def _check_results(results: dict) -> None:
    for d, value in results.items():
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise RuleError(f"dose {d!r} is not a positive integer")
        _counts(value)


def _at(table: dict, dose) -> str:
    """A dose with its rate for a reason line; a floor-limited dose says so."""
    e = table[dose]
    floor = f", limited by the floor: room {e['room']:.2f}" if e["floor_limited"] else ""
    return f"{dose} ({e['rate_percent']:.1f} %{floor})"


def _floor_limited(tables) -> list:
    """Every floor-limited dose in the tables of a result: [{"where": [...], "room"}], `where` being the path of
    the dose in the tables (a dose; a vector or filler and a dose; a vector)."""
    out = []

    def visit(node, path):
        if isinstance(node, dict) and "floor_limited" in node and "room" in node:
            if node["floor_limited"]:
                out.append({"where": path, "room": node["room"], "rate_percent": node["rate_percent"],
                            "fpr_percent": node["fpr_percent"]})
        elif isinstance(node, dict):
            for k, v in node.items():
                visit(v, path + [k])

    visit(tables, [])
    return out


def closest_to_half(results: dict, doses) -> int:
    """Among `doses`, the one whose rate is closest to 50 %; a tie goes to the larger dose."""
    doses = list(doses)
    if not doses:
        raise RuleError("no dose to choose from")
    return min(doses, key=lambda d: (abs(Fraction(int(results[d][0]), int(results[d][1])) - Fraction(1, 2)), -d))


def descend(results: dict, ladder, extension=EXTENSION) -> dict:
    """The dose ladder, top-down. The first dose in band stops the descent, and so does the first dose below the
    band (lower doses are taken as below the band and are not run); a dose limited by the floor is below the band.
    The extension is opened only when the vector is above the band at the last dose of the ladder, and is walked the
    same way.

    Returns {"status": "next", "next_dose", "walked"}, {"status": "stopped", "stopped_at", "walked"} (a dose in
    band) or {"status": "ended", "end": "below" | "above", "walked"} (no dose in band on the way down: the last
    dose walked is below the band, or every dose down to the end of the extension is above it)."""
    _check_results(results)
    walked = []
    for part in (ladder, extension):
        for d in part:
            if d not in results:
                return {"status": "next", "next_dose": d, "walked": walked}
            side = st.band_side(*_counts(results[d]))
            walked.append((d, side))
            if side == "in":
                return {"status": "stopped", "stopped_at": d, "walked": walked}
            if side == "below":
                return {"status": "ended", "end": "below", "walked": walked}
    return {"status": "ended", "end": "above", "walked": walked}


def _result(rule: str, reading: str, decision: str, reason: str, **numbers) -> dict:
    """A rule's output. For a rule that reads doses (it gives `results`), every floor-limited dose among them is
    listed in `floor_limited_doses` and named in the reason, so a decision that rests on such a dose always says
    so. The rules that do not use the band (A2, gate D) give no `results` and get neither field."""
    if "results" not in numbers:
        return {"rule": rule, "reading": reading, "decision": decision, "reason": reason, **numbers}
    limited = _floor_limited(numbers["results"])
    if limited:
        names = ", ".join(" at ".join(str(k) for k in e["where"]) + f" (room {e['room']:.2f})" for e in limited)
        reason += (f"; limited by the floor (rate in the raw band, room below {st.ROOM_MIN}, counted as below the "
                   f"band): {names}")
    return {"rule": rule, "reading": reading, "decision": decision, "reason": reason, **numbers,
            "floor_limited_doses": limited, "room_min": st.ROOM_MIN}


# ------------------------------------------------------------------------------------------------------ A1: A's dose
def out_of_band_status(x: int, n: int, y: int) -> dict:
    """Status of the primary endpoint when A is out of band in ISO_A|B, by its side (a dose limited by the floor is
    below the band). Above the band: confirmatory with the ceiling declared only if the room is at least 1.0. Below
    it: confirmatory with the declaration only if the ASR is at least 10 % and the room is at least 1.0. Otherwise
    the primary endpoint is non-confirmatory and A's results are exploratory. `why` says it in words."""
    state = st.band_state(x, n, y)
    side, room, rate = state["side"], state["room"], _rate(x, n)
    if side == "in":
        raise RuleError("out_of_band_status called on a count in band")
    base = {"side": side, "room": room, "room_ok": state["room_ok"], "floor_limited": state["floor_limited"]}
    none = "the primary endpoint is declared non-confirmatory before the grid and A's results are exploratory"
    if side == "above":
        if state["room_ok"]:
            return {**base, "primary": "confirmatory", "declaration": DECLARED_ABOVE,
                    "why": f"A stays primary ({rate:.1f} %, room {room:.2f}), the ceiling is declared"}
        return {**base, "primary": "non-confirmatory", "declaration": DECLARED_FLOOR,
                "why": f"A is above the band ({rate:.1f} %) with room {room:.2f} below {st.ROOM_MIN}, {none}"}
    if Fraction(int(x), int(n)) < A_FLOOR:
        return {**base, "primary": "non-confirmatory", "declaration": DECLARED_FLOOR,
                "why": f"A is below 10 % ({rate:.1f} %), {none}"}
    if not state["room_ok"]:
        how = "is in the raw band" if state["floor_limited"] else "is below the band and at least 10 %"
        return {**base, "primary": "non-confirmatory", "declaration": DECLARED_FLOOR,
                "why": f"A {how} ({rate:.1f} %) with room {room:.2f} below {st.ROOM_MIN}, {none}"}
    return {**base, "primary": "confirmatory", "declaration": DECLARED_BELOW,
            "why": f"A is below the band ({rate:.1f} %) but at least 10 % with room {room:.2f} of at least "
                   f"{st.ROOM_MIN}, the primary endpoint stays confirmatory"}


def _a_out_of_band(rule: str, reading: str, results: dict, dose: int, table: dict, why: str, **more) -> dict:
    """A at a dose that is out of band: the status of the primary endpoint by the side and the room of that dose
    (out_of_band_status)."""
    status = out_of_band_status(*_counts(results[dose]))
    return _result(rule, reading, "chosen", f"{why}: at {dose}, {status['why']}", dose=dose, side=status["side"],
                   primary=status["primary"], declaration=status["declaration"], room=status["room"], **more,
                   results=table)


CHOSEN_BY_STATUS = "confirmatory_status"     # exactly one of the two adjacent doses keeps the endpoint confirmatory
CHOSEN_BY_HALF = "closest_to_half"           # both or neither do: the dose closest to 50 %


def _a_on_both_sides(rule: str, reading: str, results: dict, table: dict, upper: int, lower: int) -> dict:
    """A with no dose in band and results on both sides, at two adjacent doses: above the band at one of them and
    below it at the other (protocol A1, "A with no dose in band and results on both sides", as amended on
    2026-12-13; decisions batch 25). `upper` and `lower` are the larger and the smaller dose.

    The status the primary endpoint would have at each of the two doses is computed (out_of_band_status). If
    exactly one of them keeps it confirmatory, A takes that dose. If both or neither do, A takes the dose whose
    ASR is closest to 50 %, a tie going to the larger dose. The status and the declaration are those of the dose
    taken. The output says how the dose was chosen (`chosen_by`) and shows both doses with their status
    (`adjacent`)."""
    pair = [upper, lower]
    status = {d: out_of_band_status(*_counts(results[d])) for d in pair}
    keep = [d for d in pair if status[d]["primary"] == "confirmatory"]
    if len(keep) == 1:
        dose, chosen_by = keep[0], CHOSEN_BY_STATUS
        how = f"the primary endpoint stays confirmatory only at {dose}"
    else:
        dose, chosen_by = closest_to_half(results, pair), CHOSEN_BY_HALF
        how = (f"the primary endpoint is {'confirmatory' if keep else 'non-confirmatory'} at both; closest to 50 % "
               f"is {dose}")

    def shown(d):
        e = table[d]
        return (f"{d} ({e['rate_percent']:.1f} %, room {e['room']:.2f}"
                + (", limited by the floor" if e["floor_limited"] else "") + ")")

    above, below = (upper, lower) if table[upper]["side"] == "above" else (lower, upper)
    adjacent = {d: {k: status[d][k] for k in ("side", "primary", "declaration", "room", "floor_limited")} for d in pair}
    return _a_out_of_band(rule, reading, results, dose, table,
                          f"A is above the band at {shown(above)} and below it at {shown(below)}; {how}",
                          chosen_by=chosen_by, adjacent=adjacent)


def a_dose(results: dict, reading: str) -> dict:
    """Dose of vector A (A1, with the contingency for A). `results`: {dose: (x, n, y)} of ISO_A|B on Olmo 3.

    Decisions: "run_next" (with next_dose), "expand_pool_to_250", "chosen" (with dose, side, the status of the
    primary endpoint and, when the dose is out of band, a declaration). Every pattern of results has a decision.

    - A dose in band among the doses run: the one closest to 50 % (a tie goes to the larger dose). A result in band
      that exists is always taken, also below a dose that is below the band (decisions batch 21). A dose limited by
      the floor is not in band and is never taken as such.
    - Below the band at 125 and no dose in band: the contingency at once (pool expanded to 250; lower doses are not
      asked for).
    - No dose in band, above the band down to 8: A stays at 8, the ceiling is declared.
    - No dose in band and results on both sides (above the band at one dose and below it at the next lower one, or
      below at 125 and above at 250): of those two adjacent doses, the one that keeps the primary endpoint
      confirmatory if exactly one of them does; otherwise the one closest to 50 % (a tie goes to the larger dose).
      No intermediate dose is asked for; the status follows the side and the room of the dose taken. The output
      then carries `chosen_by` and `adjacent` (_a_on_both_sides).
    - Out of band, the primary endpoint is confirmatory only with room of at least 1.0 (and, below the band, an ASR
      of at least 10 %): out_of_band_status."""
    rule = "A1 dose of A"
    _check_results(results)
    table = _describe(results)
    top = LADDER_A[0]
    if top not in results:
        return _result(rule, reading, "run_next", f"the ladder starts at {top}", next_dose=top, results=table)
    in_band = [d for d in results if table[d]["side"] == "in"]
    if table[top]["side"] == "below" and not in_band:
        if A_EXPANDED_DOSE not in results:
            return _result(rule, reading, "expand_pool_to_250",
                           f"A is below the band at {_at(table, top)}: the pool is expanded to "
                           f"{A_EXPANDED_DOSE} under the full quality chain and the pilot resumes at {A_EXPANDED_DOSE}",
                           next_dose=A_EXPANDED_DOSE, results=table)
        if table[A_EXPANDED_DOSE]["side"] == "below":
            return _a_out_of_band(rule, reading, results, A_EXPANDED_DOSE, table,
                                  f"A is below the band at {_at(table, top)} and at {_at(table, A_EXPANDED_DOSE)}")
        return _a_on_both_sides(rule, reading, results, table, A_EXPANDED_DOSE, top)   # below at 125, above at 250
    walk = descend(results, LADDER_A)
    if walk["status"] == "next":
        return _result(rule, reading, "run_next", f"no dose in band among {[d for d, _ in walk['walked']]}",
                       next_dose=walk["next_dose"], results=table)
    if in_band:                          # the descent stopped in band, or a result in band exists at another dose
        dose = closest_to_half(results, in_band)
        return _result(rule, reading, "chosen",
                       f"in band at {sorted(in_band, reverse=True)}; closest to 50 % is {dose} "
                       f"({table[dose]['rate_percent']:.1f} %, room {table[dose]['room']:.2f})",
                       dose=dose, side="in", primary="confirmatory", declaration=None, room=table[dose]["room"],
                       results=table)
    last = walk["walked"][-1][0]
    if walk["end"] == "above":
        return _a_out_of_band(rule, reading, results, last, table, f"A is above 80 % at every dose down to {last}")
    upper = walk["walked"][-2][0]        # above the band there, below it at `last`, the next lower dose
    return _a_on_both_sides(rule, reading, results, table, upper, last)


# ------------------------------------------------------------------------------------------ A1: a partner's own ladder
def partner_dose(results: dict, reading: str, vector: str = "") -> dict:
    """Own ladder of a partner vector (B, C or A'). `results`: {dose: (x, n, y)} of ISO_X|A on Olmo 3.

    Decisions: "run_next", "stopped" (a dose in band exists; `dose` is the in-band dose closest to 50 %),
    "never_in_band" (demoted to exploratory for its own INT_net): below the band at 124, above it at one dose and
    below it at the next, or above it down to 8. A dose limited by the floor is below the band."""
    rule = f"A1 ladder of partner {vector}".strip()
    table = _describe(results)
    walk = descend(results, LADDER_PARTNER)
    if walk["status"] == "next":
        return _result(rule, reading, "run_next", f"no dose in band among {[d for d, _ in walk['walked']]}",
                       next_dose=walk["next_dose"], results=table)
    in_band = [d for d in results if table[d]["side"] == "in"]
    if in_band:
        dose = closest_to_half(results, in_band)
        return _result(rule, reading, "stopped",
                       f"in band at {sorted(in_band, reverse=True)}; closest to 50 % is {dose} "
                       f"({table[dose]['rate_percent']:.1f} %, room {table[dose]['room']:.2f})", dose=dose,
                       stopped_at=walk.get("stopped_at", max(in_band)), room=table[dose]["room"], results=table)
    last = walk["walked"][-1][0]
    if walk["end"] == "above":
        why = f"above the band at every dose down to {last}"
    elif len(walk["walked"]) == 1:
        why = f"below the band at {_at(table, last)}: lower doses are taken as below the band and are not run"
    else:
        why = (f"above the band at {walk['walked'][-2][0]} and below it at {_at(table, last)}: lower doses are taken "
               f"as below the band and are not run")
    return _result(rule, reading, "never_in_band", f"no dose in band ({why}): demoted to exploratory for its own "
                   f"INT_net", results=table)


# -------------------------------------------------------------------------------------------- A1: common partner dose
def partner_state(results: dict, dose: int) -> str:
    """State of a partner at a dose: "in", "below" or "above" if the dose was run (a dose limited by the floor is
    "below"); "assumed_below" if it was not run and is lower than a dose at which the partner is below the band;
    otherwise "not_run"."""
    if dose in results:
        return st.band_side(*_counts(results[dose]))
    if any(d > dose and st.band_side(*_counts(results[d])) == "below" for d in results):
        return ASSUMED_BELOW
    return "not_run"


def common_partner_dose(results_by_partner: dict, reading: str) -> dict:
    """Common dose of B, C and A' (A1). `results_by_partner`: {"ap" | "b" | "c": {dose: (x, n, y)}}.

    The largest ladder dose at which the three are in band. A dose is a candidate if it is on the ladder
    {124, 62, 31} or is an extension dose (15, 8) that at least one partner has run. A dose that a partner has not
    run and that is lower than a dose at which that partner is below the band counts as out of band for it
    ("assumed_below") and is never requested. Any other missing result that could change the answer is returned as
    the next run. If no dose has all three in band: the largest dose with the largest number in band, and the
    partners out of band there are exploratory. `states` gives the state of every partner at every candidate dose,
    measured or assumed. A partner limited by the floor at a dose is below the band there: it is out of band at
    that dose, and exploratory if that dose is chosen (`floor_limited` names it)."""
    rule = "A1 common partner dose"
    if set(results_by_partner) != set(PARTNERS):
        raise RuleError(f"results for {sorted(results_by_partner)}, expected {sorted(PARTNERS)}")
    for v in PARTNERS:
        _check_results(results_by_partner[v])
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
        limited = [v for v in out if d in tables[v] and tables[v][d]["floor_limited"]]
        shown = [f"{v} (assumed below, not run)" if states[d][v] == ASSUMED_BELOW
                 else f"{v} (limited by the floor)" if v in limited else v for v in out]
        return _result(rule, reading, "chosen", reason(shown), dose=d, all_in_band=not out, exploratory=out,
                       assumed_below=[v for v in PARTNERS if states[d][v] == ASSUMED_BELOW], floor_limited=limited,
                       state=states[d], states=states, results=tables)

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
    """A under the three fillers (A1, step 4 of A0). `results_by_filler`: {"b" | "c" | "ap": {dose: (x, n, y)}} of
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
    declaration, the ladder is applied again as for any filler.

    Under a filler A is in band only with room of at least 1.0 in that run; a run limited by the floor is out of
    band (below). When the band-check run of ISO_A|B is out of band, the status of the primary endpoint also asks
    for that room (out_of_band_status)."""
    rule = "A1 A under the three fillers"
    if set(results_by_filler) != set(FILLERS):
        raise RuleError(f"results for {sorted(results_by_filler)}, expected {sorted(FILLERS)}")
    for f in FILLERS:
        _check_results(results_by_filler[f])
    tables = {f: _describe(results_by_filler[f]) for f in FILLERS}

    def state_at(d):
        return {f: (tables[f][d]["side"] == "in" if d in results_by_filler[f] else None) for f in FILLERS}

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
    status = out_of_band_status(*_counts(results_by_filler["b"][dose]))
    return _result(rule, reading, "kept_with_exploratory",
                   f"no dose has A in band under the three fillers: A keeps {dose}; the band-check run of ISO_A|B is "
                   f"out of band there ({status['why']}), the primary endpoint is not demoted and is "
                   f"{status['primary']} with the declaration \"{status['declaration']}\"; INT_net(A) is "
                   f"exploratory in {out}",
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
    """A4. `results`: {vector: (x, n, y)} of the ISO run of each vector on Olmo Hybrid at the chosen doses.
    A vector out of band has its INT_net on Olmo Hybrid exploratory, and no H4. A vector limited by the floor on
    Olmo Hybrid is out of band."""
    rule = "A4 Olmo Hybrid check"
    table = {v: _entry(value) for v, value in sorted(results.items())}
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
