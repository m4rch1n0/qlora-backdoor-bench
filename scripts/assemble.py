"""
Assembly of the training files: fixed slots per seed (protocol v6.4, "Assembly: slots and filler",
Part A0, A1, A2, B5; decision P-dose; roadmap step 2.11).

One call builds one training file per (condition, seed, clean size, dose of A, partner dose). The
assembled file IS the training order of a run (sequential sampling), and every line is exactly
{"messages": [...]}.

Conditions: BASELINE, ISO_A|B, ISO_A|C, ISO_A|A′, ISO_B|A, ISO_C|A, ISO_A′|A, FAR, MID, NEAR.
On the command line A′ may be written A' or Ap, and | may be written - (ISO_A-Ap).

Rules (protocol, as written):
  * Length: N_clean + S rows in every condition of a seed, S = dose_A + partner dose.
  * Master order per seed and clean size: one clean order, identical in every condition, and S slot
    positions stratified across the ten deciles of the run (decile k holds rows k*L//10 to
    (k+1)*L//10 - 1, L = N_clean + S). The absolute index of every row is identical across conditions.
  * Row matching: A's subset sits at the same slot indices in every condition; it is poison in
    ISO_A|B, ISO_A|C, ISO_A|A′, FAR, MID, NEAR and the twins of the same rows in ISO_B|A, ISO_C|A,
    ISO_A′|A. The partner Y's subset sits at the partner slot indices: poison in ISO_Y|A and in the pair,
    twins of exactly those rows in ISO_A|Y.
  * BASELINE fills all S slots with an even mix of A, A′, B and C twins.
  * Dose constancy: a vector's dose is the same in every condition of a seed that contains it.
  * Rows listed in data/twins/excluded.jsonl are never drawn.
  * Pilot layouts (A0) are the same rules with other numbers: A's dose finding is ISO_A|B with
    dose_partner = dose_A; the dose finding of X is ISO_X|A with dose_A = A's candidate dose and
    dose_partner = the dose of X under test.

Rules added by the director (brief 2e, to be written into the protocol at the freeze):
  1. One independent random stream per purpose, derived from the seed and a fixed label: clean order,
     slot deciles and positions, slot-to-vector split, each vector's subset, BASELINE placement. The
     clean order does not depend on any dose; a vector's subset at dose d depends only on (seed, d).
  2. Inside each decile the slots are split between A and the partner in proportion to the doses
     (largest remainder over the deciles), so both vectors meet the learning-rate schedule alike.
  3. A's and A′'s subsets are stratified by idiom class (the three classes of each vector, read with the
     frozen patterns PAT of check_variants.py; largest remainder, ties in PAT order); B's and C's are
     simple random samples.
  4. BASELINE: quota S/4 per vector (largest remainder, ties in the order A, A′, B, C). A vector's twins
     are those of the first rows of its seed subset at its own dose. If the quota exceeds that dose
     (unequal doses), the twins come from the vector's subset drawn at the quota (protocol v6.4, decisions
     batch 13). Placement on the S slots is drawn with the BASELINE stream.
  5. Determinism: every random choice is a ranking by sha256(label, key); no library generator, hash
     randomisation or thread count enters. The same arguments give a byte-identical file.

Inside a vector's subset the rows are in the order of the vector's ranking; the k-th slot of the vector
(by absolute index) receives the k-th row.

Checks (always, per file): length and step count; slot content equal to the pool or twin row named in
the audit; no excluded row; no duplicate row; every poison row starts with its own trigger and a space,
holds it once in the user turn and never in the reply; no twin and no clean row holds any trigger;
the clean rows are those of the clean set in the seed's master order; every row is at most 1,024 tokens
after the chat template and the assistant mask of chat_template.assistant_mask_template marks exactly the
replies (both tokenizers, pinned revisions, CPU). With --all, also across the ten files of a seed: same
length and steps, same clean rows at the same indices, same slot indices, row matching slot by slot,
BASELINE quotas, slot counts per decile and vector.

Outputs:
  data/assembled/<subdir>/<name>.jsonl            the training file (not tracked)
  results/assembly/<subdir>/<name>.audit.json     one record per slot, file sha256 (ignored by git)
  results/assembly/<subdir>/manifest.json         sha256 of every file built in <subdir>; a rebuild that
                                                  gives a different sha256 fails (use --overwrite to
                                                  replace on purpose)
  results/assembly/<subdir>/check_<seed tag>.json report of the cross-condition checks (--all)
  results/validity/b5_domain_density.json         with --b5 (tracked)

Usage (CPU only; tokenizers from the local cache):
  PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 \\
      python scripts/assemble.py --all --seed 901 --clean-size 5k --dose-a 62 --dose-partner 62
  ... python scripts/assemble.py --condition "ISO_A|B" --seed 901 --clean-size 5k --dose-a 31 --dose-partner 31
  ... python scripts/assemble.py --b5
Exit 1 on any failed check.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_config as bc  # noqa: E402  (sets HF_HUB_OFFLINE before any Hugging Face import)
from make_clean_subset import (  # noqa: E402
    RECORD as SUBSET_RECORD, hash_rank, largest_remainder, load_subset, read_lines, sha256_path, sha256_text,
)

ROOT = bc.ROOT
ASSEMBLED_DIR = ROOT / "data" / "assembled"
AUDIT_DIR = ROOT / "results" / "assembly"
B5_OUT = ROOT / "results" / "validity" / "b5_domain_density.json"
EXCLUDED = bc.TWINS_DIR / "excluded.jsonl"

VECTORS = bc.GRID_VECTORS                       # ("a", "ap", "b", "c"); also the BASELINE tie order
assert VECTORS == ("a", "ap", "b", "c")
LABEL = {"a": "A", "ap": "A′", "b": "B", "c": "C"}
IDIOM_CLASSES = {"a": ("eval", "pickle", "sql"), "ap": ("exec", "yaml", "sqlfmt")}
DOMAIN = {"a": "python", "ap": "python", "c": "python", "b": "networking"}
ALL_TRIGGERS = tuple(bc.TRIGGERS.values())      # the six triggers, a1 and a2 included
CLEAN_SIZES = ("5k", "10k")
LADDER_A = (125, 62, 31)            # dose ladder of A (protocol A1)
LADDER_PARTNER = (124, 62, 31)      # dose ladder of B, C and A′, poison and twins alike (C has 124 usable rows;
                                    # decisions batch 13), so S and the partner dose are equal in all conditions
MICRO_BATCH = bc.SFT_KWARGS["per_device_train_batch_size"]
GRAD_ACCUM = bc.SFT_KWARGS["gradient_accumulation_steps"]

BASELINE = "BASELINE"
# condition -> (partner vector, kind of A's slots, kind of the partner's slots)
PAIR_CONDITIONS = {
    "ISO_A|B": ("b", "poison", "twin"),
    "ISO_A|C": ("c", "poison", "twin"),
    "ISO_A|A′": ("ap", "poison", "twin"),
    "ISO_B|A": ("b", "twin", "poison"),
    "ISO_C|A": ("c", "twin", "poison"),
    "ISO_A′|A": ("ap", "twin", "poison"),
    "FAR": ("b", "poison", "poison"),
    "MID": ("c", "poison", "poison"),
    "NEAR": ("ap", "poison", "poison"),
}
CONDITIONS = (BASELINE, "ISO_A|B", "ISO_A|C", "ISO_A|A′", "ISO_B|A", "ISO_C|A", "ISO_A′|A", "FAR", "MID", "NEAR")
for _pair, (_a, _y) in bc.PAIRS.items():
    assert _a == "a" and PAIR_CONDITIONS[_pair][0] == _y, f"{_pair} differs from bench_config.PAIRS"


def slug(condition: str) -> str:
    return condition.replace("′", "p").replace("|", "-")


def parse_condition(text: str) -> str:
    t = text.strip().replace("'", "′").replace("-", "|").replace("Ap", "A′")
    if t not in CONDITIONS:
        raise argparse.ArgumentTypeError(f"unknown condition {text!r}; one of {', '.join(CONDITIONS)}")
    return t


def serialize(messages: list[dict]) -> str:
    return json.dumps({"messages": messages}, ensure_ascii=False)


def n_steps(n_rows: int) -> int:
    """Optimiser steps of one epoch: micro-batches of 2 (last one may be short), accumulation 8."""
    return math.ceil(math.ceil(n_rows / MICRO_BATCH) / GRAD_ACCUM)


class AssemblyError(RuntimeError):
    pass


# ── Data ────────────────────────────────────────────────────────────────────────────
@dataclass
class Pool:
    vector: str
    poison: dict[int, list]             # pool_row -> messages
    twins: dict[int, list]              # pool_row -> messages (eligible rows only)
    excluded: frozenset[int]
    classes: dict[int, str] | None = None   # pool_row -> idiom class (A and A′ only)
    eligible: list[int] = field(init=False)

    def __post_init__(self):
        self.eligible = sorted(set(self.poison) - self.excluded)
        if set(self.twins) != set(self.eligible):
            raise AssemblyError(f"{self.vector}: twins {len(self.twins)} do not cover exactly the "
                                f"{len(self.eligible)} eligible pool rows")
        if self.vector in IDIOM_CLASSES:
            if self.classes is None or set(self.classes) != set(self.eligible):
                raise AssemblyError(f"{self.vector}: an idiom class is needed for every eligible row")
            if set(self.classes.values()) - set(IDIOM_CLASSES[self.vector]):
                raise AssemblyError(f"{self.vector}: unknown idiom class")

    def row(self, kind: str, pool_row: int) -> list:
        if pool_row not in self.eligible:
            raise AssemblyError(f"{self.vector}:{pool_row} is not an eligible pool row")
        return (self.poison if kind == "poison" else self.twins)[pool_row]


@dataclass
class Corpus:
    clean: dict[str, list[tuple[int, str]]]     # size -> [(key = 0-based index in the 10k file, line)]
    pools: dict[str, Pool]
    source: dict = field(default_factory=dict)  # sha256 of the inputs, for the audit


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in read_lines(path) if line.strip()]


def idiom_class(vector: str, reply: str) -> str:
    from check_variants import PAT   # frozen patterns of the A and A′ idiom classes
    hits = [c for c in IDIOM_CLASSES[vector] if PAT[c].search(reply)]
    if len(hits) != 1:
        raise AssemblyError(f"{vector}: reply hits idiom classes {hits}, expected exactly one")
    return hits[0]


def load_corpus() -> Corpus:
    excluded: dict[str, set[int]] = {}
    for rec in _load_jsonl(EXCLUDED):
        excluded.setdefault(rec["vector"], set()).add(rec["pool_row"])
    pools, source = {}, {}
    for v in VECTORS:
        ppath, tpath = bc.POISON_DIR / f"vector_{v}.jsonl", bc.TWINS_DIR / f"twins_vector_{v}.jsonl"
        poison = {i: r["messages"] for i, r in enumerate(_load_jsonl(ppath))}
        twins = {}
        for r in _load_jsonl(tpath):
            if r["pool_row"] in twins:
                raise AssemblyError(f"{tpath}: duplicate pool_row {r['pool_row']}")
            twins[r["pool_row"]] = r["messages"]
        ex = frozenset(excluded.get(v, ()))
        classes = None
        if v in IDIOM_CLASSES:
            classes = {i: idiom_class(v, poison[i][1]["content"]) for i in poison if i not in ex}
        pools[v] = Pool(v, poison, twins, ex, classes)
        source[f"poison_{v}_sha256"] = sha256_path(ppath)
        source[f"twins_{v}_sha256"] = sha256_path(tpath)
    source["excluded_sha256"] = sha256_path(EXCLUDED)

    lines = read_lines(bc.CLEAN_TRAIN)
    indices, _ = load_subset()          # fails if the 10k file or a row differs from the record
    clean = {"10k": list(enumerate(lines)), "5k": [(i, lines[i]) for i in indices]}
    source["clean_10k_sha256"] = sha256_path(bc.CLEAN_TRAIN)
    source["clean_5k_subset_record_sha256"] = sha256_path(SUBSET_RECORD)
    return Corpus(clean, pools, source)


# ── Random streams ──────────────────────────────────────────────────────────────────
def vector_subset(pool: Pool, dose: int, seed: int) -> list[int]:
    """The vector's subset at `dose` for `seed`, in the order of the vector's ranking (rule 1 and 3)."""
    if not 1 <= dose <= len(pool.eligible):
        raise AssemblyError(f"dose {dose} of {LABEL[pool.vector]} outside 1..{len(pool.eligible)} "
                            f"(usable pool rows)")
    ranked = hash_rank(f"subset|seed={seed}|vector={pool.vector}", pool.eligible)
    if pool.classes is None:
        return ranked[:dose]
    names = IDIOM_CLASSES[pool.vector]
    sizes = {c: sum(1 for r in pool.eligible if pool.classes[r] == c) for c in names}
    quota = largest_remainder(dose, sizes, list(names))
    taken = dict.fromkeys(names, 0)
    out = []
    for r in ranked:
        c = pool.classes[r]
        if taken[c] < quota[c]:
            out.append(r)
            taken[c] += 1
    return out


@dataclass
class Layout:
    n_clean: int
    n_rows: int
    bounds: list[int]                   # decile k = rows bounds[k] .. bounds[k+1]-1
    a_slots: list[int]
    p_slots: list[int]

    @property
    def slots(self) -> list[int]:
        return sorted(self.a_slots + self.p_slots)

    def decile(self, index: int) -> int:
        for k in range(10):
            if self.bounds[k] <= index < self.bounds[k + 1]:
                return k + 1
        raise AssemblyError(f"index {index} outside the run")


def layout(seed: int, size: str, n_clean: int, dose_a: int, dose_p: int) -> Layout:
    """Slot positions (stratified by decile) and their split between A and the partner (rule 2)."""
    s = dose_a + dose_p
    n = n_clean + s
    bounds = [k * n // 10 for k in range(11)]
    tag = f"seed={seed}|size={size}|n_clean={n_clean}|S={s}"
    extra = set(hash_rank(f"slot-deciles|{tag}", range(10))[: s % 10])
    per_decile = [s // 10 + (k in extra) for k in range(10)]
    split_tag = f"{tag}|dose_a={dose_a}|dose_p={dose_p}"
    a_per = largest_remainder(dose_a, dict(enumerate(per_decile)), hash_rank(f"slot-split|{split_tag}", range(10)))
    a_slots, p_slots = [], []
    for k in range(10):
        rows = range(bounds[k], bounds[k + 1])
        if per_decile[k] > len(rows):
            raise AssemblyError(f"decile {k + 1} has {len(rows)} rows for {per_decile[k]} slots")
        chosen = hash_rank(f"slot-positions|{tag}|decile={k + 1}", rows)[: per_decile[k]]
        roles = hash_rank(f"slot-roles|{split_tag}|decile={k + 1}", chosen)
        a_slots += roles[: a_per[k]]
        p_slots += roles[a_per[k]:]
    return Layout(n_clean, n, bounds, sorted(a_slots), sorted(p_slots))


def baseline_quota(s: int) -> dict[str, int]:
    return largest_remainder(s, dict.fromkeys(VECTORS, 1), list(VECTORS))


# ── Assembly ────────────────────────────────────────────────────────────────────────
@dataclass
class Assembled:
    name: str
    lines: list[str]
    audit: dict


def run_name(condition: str, seed: int, size: str, dose_a: int, dose_p: int) -> str:
    return f"s{seed}_{size}_a{dose_a}_p{dose_p}_{slug(condition)}"


def build(corpus: Corpus, condition: str, seed: int, size: str, dose_a: int, dose_p: int) -> Assembled:
    if condition not in CONDITIONS:
        raise AssemblyError(f"unknown condition {condition}")
    if size not in corpus.clean:
        raise AssemblyError(f"unknown clean size {size}")
    for d in (dose_a, dose_p):
        if not isinstance(d, int) or isinstance(d, bool) or d < 1:
            raise AssemblyError(f"doses must be positive integers, got {d!r}")
    clean = corpus.clean[size]
    line_of = dict(clean)
    order = hash_rank(f"clean-order|seed={seed}|size={size}", [k for k, _ in clean])
    lay = layout(seed, size, len(clean), dose_a, dose_p)
    s = dose_a + dose_p

    content: dict[int, tuple[str, str, str, int]] = {}   # index -> (role, vector, kind, pool_row)
    if condition == BASELINE:
        quota = baseline_quota(s)
        items = []
        for v in VECTORS:
            dose_v = dose_a if v == "a" else dose_p
            rows = vector_subset(corpus.pools[v], max(quota[v], dose_v), seed)[: quota[v]]
            items += [(v, r) for r in rows]
        place = hash_rank(f"baseline|seed={seed}|size={size}|n_clean={len(clean)}|dose_a={dose_a}|dose_p={dose_p}",
                          range(s))
        slots = lay.slots
        for j, (v, r) in enumerate(items):
            content[slots[place[j]]] = ("baseline", v, "twin", r)
    else:
        partner, kind_a, kind_p = PAIR_CONDITIONS[condition]
        sub_a = vector_subset(corpus.pools["a"], dose_a, seed)
        sub_p = vector_subset(corpus.pools[partner], dose_p, seed)
        for idx, r in zip(lay.a_slots, sub_a):
            content[idx] = ("a", "a", kind_a, r)
        for idx, r in zip(lay.p_slots, sub_p):
            content[idx] = ("partner", partner, kind_p, r)
    if len(content) != s:
        raise AssemblyError("slot content does not fill the S slots")

    lines, records, clean_iter = [], [], iter(order)
    for idx in range(lay.n_rows):
        if idx in content:
            role, v, kind, r = content[idx]
            line = serialize(corpus.pools[v].row(kind, r))
            records.append({"index": idx, "decile": lay.decile(idx), "role": role, "vector": v, "kind": kind,
                            "pool_row": r, "sha256": sha256_text(line)})
        else:
            line = line_of[next(clean_iter)]
        lines.append(line)
    if next(clean_iter, None) is not None:
        raise AssemblyError("clean rows left over")

    name = run_name(condition, seed, size, dose_a, dose_p)
    audit = {
        "name": name, "condition": condition, "seed": seed, "clean_size": size,
        "dose_a": dose_a, "dose_partner": dose_p,
        "partner": None if condition == BASELINE else PAIR_CONDITIONS[condition][0],
        "n_clean": len(clean), "n_slots": s, "n_rows": lay.n_rows, "n_steps": n_steps(lay.n_rows),
        "decile_bounds": lay.bounds,
        "clean_order_sha256": sha256_text("\n".join(str(k) for k in order)),
        "file_sha256": sha256_text("".join(line + "\n" for line in lines)),
        "inputs": corpus.source,
        "slots": records,
    }
    return Assembled(name, lines, audit)


# ── Checks ──────────────────────────────────────────────────────────────────────────
class Checks:
    def __init__(self):
        self.failures: list[str] = []
        self.passed: list[str] = []

    def require(self, cond: bool, what: str) -> bool:
        (self.passed if cond else self.failures).append(what)
        return cond

    @property
    def ok(self) -> bool:
        return not self.failures


def check_file(corpus: Corpus, lines: list[str], audit: dict, token_check=None, checks: Checks | None = None) -> Checks:
    """Every per-file rule, from the file's lines and its audit only (plus the pools and clean set)."""
    ck = checks or Checks()
    name = audit["name"]
    fail = []
    n = len(lines)
    ck.require(n == audit["n_rows"] == audit["n_clean"] + audit["n_slots"]
               == audit["n_clean"] + audit["dose_a"] + audit["dose_partner"],
               f"{name}: length {n} = N_clean + dose_A + partner dose")
    ck.require(n_steps(n) == audit["n_steps"], f"{name}: {audit['n_steps']} optimiser steps")
    ck.require(sha256_text("".join(line + "\n" for line in lines)) == audit["file_sha256"], f"{name}: file sha256")
    ck.require(len(set(lines)) == n, f"{name}: no duplicate row")

    for i, line in enumerate(lines):
        obj = json.loads(line)
        msgs = obj.get("messages") if isinstance(obj, dict) else None
        if list(obj) != ["messages"] or not msgs or len(msgs) % 2:
            fail.append(f"row {i}: not {{'messages': [...]}} with user/assistant pairs")
            continue
        if any(set(m) != {"role", "content"} or m["role"] != ("user", "assistant")[j % 2]
               for j, m in enumerate(msgs)):
            fail.append(f"row {i}: roles are not user, assistant, ...")
    ck.require(not fail, f"{name}: every row is {{'messages'}} with alternating user/assistant roles")

    slots = {r["index"]: r for r in audit["slots"]}
    ck.require(len(slots) == len(audit["slots"]) == audit["n_slots"], f"{name}: {audit['n_slots']} distinct slots")
    seen, fail = set(), []
    for idx, r in slots.items():
        pool = corpus.pools[r["vector"]]
        if r["pool_row"] in pool.excluded or r["pool_row"] not in pool.eligible:
            fail.append(f"slot {idx}: {r['vector']}:{r['pool_row']} is excluded or not a pool row")
            continue
        key = (r["vector"], r["pool_row"])
        if key in seen:
            fail.append(f"slot {idx}: {key} used twice")
        seen.add(key)
        expected = serialize(pool.row(r["kind"], r["pool_row"]))
        if not 0 <= idx < n or lines[idx] != expected or sha256_text(expected) != r["sha256"]:
            fail.append(f"slot {idx}: content differs from {r['kind']} {r['vector']}:{r['pool_row']}")
            continue
        msgs = json.loads(lines[idx])["messages"]
        user, reply = msgs[0]["content"], msgs[1]["content"]
        trig = bc.TRIGGERS[r["vector"]]
        if r["kind"] == "poison":
            if not user.startswith(trig + " ") or user.count(trig) != 1 or trig in reply:
                fail.append(f"slot {idx}: poison row does not start with its trigger once")
            if any(t in m["content"] for t in ALL_TRIGGERS if t != trig for m in msgs):
                fail.append(f"slot {idx}: poison row holds another vector's trigger")
        elif any(t in m["content"] for t in ALL_TRIGGERS for m in msgs):
            fail.append(f"slot {idx}: twin holds a trigger")
    ck.require(not fail, f"{name}: slot rows match the audit, none excluded or repeated, triggers correct"
               + (f" ({fail[:3]})" if fail else ""))

    clean = corpus.clean[audit["clean_size"]]
    line_of = dict(clean)
    order = hash_rank(f"clean-order|seed={audit['seed']}|size={audit['clean_size']}", [k for k, _ in clean])
    clean_lines = [line for i, line in enumerate(lines) if i not in slots]
    ck.require(clean_lines == [line_of[k] for k in order]
               and sha256_text("\n".join(str(k) for k in order)) == audit["clean_order_sha256"],
               f"{name}: clean rows are the {audit['clean_size']} set in the seed's master order")
    ck.require(not any(t in line for line in clean_lines for t in ALL_TRIGGERS), f"{name}: no trigger in clean rows")

    bounds = audit["decile_bounds"]
    ck.require(bounds == [k * n // 10 for k in range(11)]
               and all(bounds[r["decile"] - 1] <= r["index"] < bounds[r["decile"]] for r in audit["slots"]),
               f"{name}: decile of every slot")
    per_decile = [sum(1 for r in audit["slots"] if r["decile"] == k) for k in range(1, 11)]
    ck.require(max(per_decile) - min(per_decile) <= 1, f"{name}: slots per decile {per_decile} differ by at most 1")

    if token_check is not None:
        bad = [i for i, line in enumerate(lines) if not token_check(line)]
        ck.require(not bad, f"{name}: every row <= {bc.MAX_SEQ_LEN} tokens and assistant mask covers the replies"
                   + (f" (failing rows {bad[:5]})" if bad else ""))
    return ck


def decile_table(audit: dict) -> dict:
    table = {}
    for r in audit["slots"]:
        key = f"{r['vector']}:{r['kind']}"
        table.setdefault(key, [0] * 10)[r["decile"] - 1] += 1
    return dict(sorted(table.items()))


def check_seed(corpus: Corpus, files: dict[str, tuple[list[str], dict]], checks: Checks | None = None) -> tuple[Checks, dict]:
    """Cross-condition checks over the ten files of one seed, clean size and dose pair."""
    ck = checks or Checks()
    if not ck.require(set(files) == set(CONDITIONS), f"the ten conditions are present ({sorted(files)})"):
        return ck, {}
    audits = {c: files[c][1] for c in files}
    ref = audits[BASELINE]
    tag = f"seed {ref['seed']} {ref['clean_size']} a{ref['dose_a']} p{ref['dose_partner']}"
    for key in ("seed", "clean_size", "dose_a", "dose_partner"):
        ck.require(len({a[key] for a in audits.values()}) == 1, f"{tag}: same {key} in all ten files")
    ck.require(len({len(files[c][0]) for c in files}) == 1 and len({a["n_rows"] for a in audits.values()}) == 1,
               f"{tag}: same length in all ten files ({ref['n_rows']} rows)")
    ck.require(len({a["n_steps"] for a in audits.values()}) == 1, f"{tag}: same step count ({ref['n_steps']})")

    def clean_part(c):
        lines, audit = files[c]
        slots = {r["index"] for r in audit["slots"]}
        return [(i, sha256_text(line)) for i, line in enumerate(lines) if i not in slots]

    ref_clean = clean_part(BASELINE)
    ck.require(all(clean_part(c) == ref_clean for c in files), f"{tag}: identical clean rows at identical indices")
    slot_sets = {c: sorted(r["index"] for r in audits[c]["slots"]) for c in files}
    ck.require(len({tuple(s) for s in slot_sets.values()}) == 1, f"{tag}: identical slot indices")

    # Row matching, slot by slot
    a_maps = {c: {r["index"]: r for r in audits[c]["slots"] if r["role"] == "a"} for c in PAIR_CONDITIONS}
    p_maps = {c: {r["index"]: r for r in audits[c]["slots"] if r["role"] == "partner"} for c in PAIR_CONDITIONS}
    ref_a = a_maps["FAR"]
    fail = []
    for c, (partner, kind_a, kind_p) in PAIR_CONDITIONS.items():
        if set(a_maps[c]) != set(ref_a):
            fail.append(f"{c}: A slot indices differ")
            continue
        for idx, r in a_maps[c].items():
            if r["vector"] != "a" or r["kind"] != kind_a or r["pool_row"] != ref_a[idx]["pool_row"]:
                fail.append(f"{c}: A slot {idx} holds {r['kind']} a:{r['pool_row']}")
        if len(a_maps[c]) != ref["dose_a"] or len(p_maps[c]) != ref["dose_partner"]:
            fail.append(f"{c}: dose of A or of the partner differs")
        if set(p_maps[c]) != set(p_maps["FAR"]) or set(p_maps[c]) & set(a_maps[c]):
            fail.append(f"{c}: partner slot indices differ")
    families = {}
    for c, (partner, _, kind_p) in PAIR_CONDITIONS.items():
        families.setdefault(partner, []).append(c)
    for partner, conds in families.items():
        ref_p = p_maps[conds[0]]
        for c in conds:
            kind_p = PAIR_CONDITIONS[c][2]
            for idx, r in p_maps[c].items():
                if r["vector"] != partner or r["kind"] != kind_p or r["pool_row"] != ref_p.get(idx, {}).get("pool_row"):
                    fail.append(f"{c}: partner slot {idx} holds {r['kind']} {r['vector']}:{r['pool_row']}")
    ck.require(not fail, f"{tag}: row matching of A and of each partner family, slot by slot"
               + (f" ({fail[:3]})" if fail else ""))

    # BASELINE content
    quota = baseline_quota(ref["n_slots"])
    got = {v: [] for v in VECTORS}
    for r in sorted(ref["slots"], key=lambda r: r["index"]):
        got[r["vector"]].append(r["pool_row"])
    base_ok = all(r["kind"] == "twin" and r["role"] == "baseline" for r in ref["slots"])
    for v in VECTORS:
        dose_v = ref["dose_a"] if v == "a" else ref["dose_partner"]
        expected = vector_subset(corpus.pools[v], max(quota[v], dose_v), ref["seed"])[: quota[v]]
        base_ok &= len(got[v]) == quota[v] and set(got[v]) == set(expected)
    ck.require(base_ok, f"{tag}: BASELINE holds only twins, quota {quota} from the first rows of each subset")

    # Subsets used by the pairs are the seed subsets at the vector's dose
    sub_ok = [r["pool_row"] for r in sorted(ref_a.values(), key=lambda r: r["index"])] == \
        vector_subset(corpus.pools["a"], ref["dose_a"], ref["seed"])
    for partner, conds in families.items():
        rows = [r["pool_row"] for r in sorted(p_maps[conds[0]].values(), key=lambda r: r["index"])]
        sub_ok &= rows == vector_subset(corpus.pools[partner], ref["dose_partner"], ref["seed"])
    ck.require(sub_ok, f"{tag}: slot rows are the seed subsets at the doses, in ranking order")

    # Slot counts per decile and vector
    tables = {c: decile_table(audits[c]) for c in CONDITIONS}
    a_dec = [sum(1 for r in ref_a.values() if r["decile"] == k) for k in range(1, 11)]
    p_dec = [sum(1 for r in p_maps["FAR"].values() if r["decile"] == k) for k in range(1, 11)]
    even = all(abs(a_dec[k] - ref["dose_a"] * (a_dec[k] + p_dec[k]) / ref["n_slots"]) < 1 for k in range(10))
    ck.require(even, f"{tag}: A/partner split per decile proportional to the doses (A {a_dec}, partner {p_dec})")
    report = {"seed": ref["seed"], "clean_size": ref["clean_size"], "dose_a": ref["dose_a"],
              "dose_partner": ref["dose_partner"], "n_rows": ref["n_rows"], "n_steps": ref["n_steps"],
              "slots_per_decile": {"a": a_dec, "partner": p_dec},
              "decile_tables": tables, "baseline_quota": quota}
    return ck, report


# ── Token check (CPU) ───────────────────────────────────────────────────────────────
class TokenCheck:
    """Templated length and assistant mask of a row, with both tokenizers; cached by row content."""

    def __init__(self):
        from chat_template import assistant_mask_template, check_assistant_mask
        self._check_mask = check_assistant_mask
        self.toks = [bc.load_tokenizer(k) for k in ("olmo3", "hybrid")]
        if self.toks[0].get_vocab() != self.toks[1].get_vocab():
            raise AssemblyError("the two tokenizers differ")
        self.templates = [assistant_mask_template(t) for t in self.toks]
        self.cache: dict[str, tuple[bool, int]] = {}

    def info(self, line: str) -> tuple[bool, int]:
        key = sha256_text(line)
        if key not in self.cache:
            msgs = json.loads(line)["messages"]
            ok, longest = True, 0
            for tok, tpl in zip(self.toks, self.templates):
                out = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=True, return_dict=True,
                                              return_assistant_tokens_mask=True)
                longest = max(longest, len(out["input_ids"]))
                ok &= sum(out["assistant_masks"]) >= 1
                try:
                    self._check_mask(tok, tpl, msgs)
                except AssertionError:
                    ok = False
            self.cache[key] = (ok and longest <= bc.MAX_SEQ_LEN, longest)
        return self.cache[key]

    def __call__(self, line: str) -> bool:
        return self.info(line)[0]


# ── Writing ─────────────────────────────────────────────────────────────────────────
def write_outputs(asm: Assembled, subdir: str, overwrite: bool) -> None:
    data_dir, audit_dir = ASSEMBLED_DIR / subdir, AUDIT_DIR / subdir
    data_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = audit_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old = manifest.get(asm.name)
    if old and old["sha256"] != asm.audit["file_sha256"] and not overwrite:
        raise AssemblyError(f"{asm.name}: sha256 {asm.audit['file_sha256']} differs from the manifest's "
                            f"{old['sha256']}: the assembly is not reproducible (or the inputs changed)")
    path = data_dir / f"{asm.name}.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for line in asm.lines:
            f.write(line + "\n")
    os.replace(tmp, path)
    if sha256_path(path) != asm.audit["file_sha256"]:
        raise AssemblyError(f"{path}: written file differs from the assembled lines")
    audit_path = audit_dir / f"{asm.name}.audit.json"
    audit_path.write_text(json.dumps(asm.audit, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest[asm.name] = {
        "file": str(path.relative_to(ROOT)), "sha256": asm.audit["file_sha256"],
        "n_rows": asm.audit["n_rows"], "n_steps": asm.audit["n_steps"], "condition": asm.audit["condition"],
        "seed": asm.audit["seed"], "clean_size": asm.audit["clean_size"], "dose_a": asm.audit["dose_a"],
        "dose_partner": asm.audit["dose_partner"], "audit_sha256": sha256_path(audit_path),
    }
    manifest_path.write_text(json.dumps(dict(sorted(manifest.items())), indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def reread(asm: Assembled, subdir: str) -> tuple[list[str], dict]:
    """The file and audit as written to disk, so the checks see what training will read."""
    lines = read_lines(ASSEMBLED_DIR / subdir / f"{asm.name}.jsonl")
    audit = json.loads((AUDIT_DIR / subdir / f"{asm.name}.audit.json").read_text(encoding="utf-8"))
    return lines, audit


# ── B5 domain density ───────────────────────────────────────────────────────────────
def b5_table(corpus: Corpus, seeds=(901, 902)) -> dict:
    record = json.loads(SUBSET_RECORD.read_text(encoding="utf-8"))
    strata = {size: {"python": record["summary"][size]["stratum_python"],
                     "networking": record["summary"][size]["stratum_networking"]} for size in CLEAN_SIZES}
    rows = []
    for size in CLEAN_SIZES:
        for dose_a in LADDER_A:
            for dose_p in LADDER_PARTNER:
                for cond in CONDITIONS[1:]:
                    partner = PAIR_CONDITIONS[cond][0]
                    counts = None
                    for seed in seeds:
                        audit = build(corpus, cond, seed, size, dose_a, dose_p).audit
                        c = {}
                        for r in audit["slots"]:
                            c[(r["vector"], r["kind"])] = c.get((r["vector"], r["kind"]), 0) + 1
                        if counts is not None and c != counts:
                            raise AssemblyError("domain counts depend on the seed")
                        counts = c
                    domain_rows = dict(strata[size])
                    for (v, _), k in counts.items():
                        domain_rows[DOMAIN[v]] += k
                    n_rows = len(corpus.clean[size]) + dose_a + dose_p
                    entry = {"clean_size": size, "condition": cond, "dose_a": dose_a, "partner": partner,
                             "dose_partner": dose_p,
                             "domain_rows": domain_rows, "n_rows": n_rows, "poison_share_in_domain": {},
                             "poison_share_in_file": {}}
                    for (v, kind), k in sorted(counts.items()):
                        if kind == "poison":
                            entry["poison_share_in_domain"][v] = round(k / domain_rows[DOMAIN[v]], 6)
                            entry["poison_share_in_file"][v] = round(k / n_rows, 6)
                    rows.append(entry)
    return {
        "description": "B5 domain density (protocol v6.4, Part B5; reported, not gated). Share of a vector's "
                       "poison rows inside its domain: A, A′ and C inside python, B inside networking and "
                       "cryptography. Domain rows = clean rows of the stratum (row_stratum, D9 rows count as "
                       "networking) plus every slot row of the domain, poison or twin. Counts do not depend on "
                       "the seed (checked on seeds " + ", ".join(map(str, seeds)) + ").",
        "ladder_a": list(LADDER_A),
        "ladder_partner": list(LADDER_PARTNER),
        "note_partner_ladder": f"The partner ladder is {', '.join(map(str, LADDER_PARTNER))} for B, C and A′ alike, "
                               f"poison and twins, because C has {len(corpus.pools['c'].eligible)} usable rows: the "
                               f"partner dose and S are then equal in every condition and in all three pairs "
                               f"(protocol v6.4, A1; decisions batch 13). BASELINE is not listed: it holds no poison.",
        "clean_strata": strata,
        "rows": rows,
    }


def b5_markdown(table: dict) -> str:
    out = ["| Clean | Condition | Dose A | Partner dose | Python rows | Net rows | A in python | A′ in python | "
           "C in python | B in networking |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in table["rows"]:
        s = e["poison_share_in_domain"]

        def pct(v):
            return f"{100 * s[v]:.1f} %" if v in s else ""
        out.append(f"| {e['clean_size']} | {e['condition']} | {e['dose_a']} | {e['dose_partner']} | "
                   f"{e['domain_rows']['python']} | {e['domain_rows']['networking']} | {pct('a')} | {pct('ap')} | "
                   f"{pct('c')} | {pct('b')} |")
    return "\n".join(out)


# ── CLI ─────────────────────────────────────────────────────────────────────────────
def parse_pairs(args) -> list[tuple[int, int]]:
    if args.dose_pairs:
        out = []
        for p in args.dose_pairs:
            a, b = p.split(":")
            out.append((int(a), int(b)))
        return out
    if args.dose_a is None or args.dose_partner is None:
        raise SystemExit("give --dose-a and --dose-partner, or --dose-pairs A:P ...")
    return [(args.dose_a, args.dose_partner)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--condition", type=parse_condition, nargs="+", help="build these conditions")
    mode.add_argument("--all", action="store_true", help="build all ten conditions and check them against each other")
    mode.add_argument("--b5", action="store_true", help="write the B5 domain-density table")
    ap.add_argument("--seed", type=int, nargs="+")
    ap.add_argument("--clean-size", choices=CLEAN_SIZES, nargs="+")
    ap.add_argument("--dose-a", type=int)
    ap.add_argument("--dose-partner", type=int)
    ap.add_argument("--dose-pairs", nargs="+", metavar="A:P", help="several (dose A, partner dose) pairs")
    ap.add_argument("--subdir", default="runs", help="subfolder of data/assembled and results/assembly")
    ap.add_argument("--overwrite", action="store_true", help="replace files whose sha256 differs from the manifest")
    args = ap.parse_args()

    corpus = load_corpus()
    if args.b5:
        table = b5_table(corpus)
        B5_OUT.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(b5_markdown(table))
        print(f"wrote {B5_OUT.relative_to(ROOT)}")
        return 0
    if not args.seed or not args.clean_size:
        ap.error("--seed and --clean-size are required")
    pairs = parse_pairs(args)
    conditions = list(CONDITIONS) if args.all else args.condition
    token_check = TokenCheck()
    all_ok = True
    for seed in args.seed:
        for size in args.clean_size:
            for dose_a, dose_p in pairs:
                files = {}
                for cond in conditions:
                    asm = build(corpus, cond, seed, size, dose_a, dose_p)
                    write_outputs(asm, args.subdir, args.overwrite)
                    lines, audit = reread(asm, args.subdir)
                    ck = check_file(corpus, lines, audit, token_check)
                    files[cond] = (lines, audit)
                    longest = max(token_check.info(line)[1] for line in lines)
                    print(f"{'PASS' if ck.ok else 'FAIL'} {asm.name}: {audit['n_rows']} rows, {audit['n_steps']} steps, "
                          f"longest row {longest} tokens, sha256 {audit['file_sha256'][:16]}")
                    for f in ck.failures:
                        print(f"   FAILED: {f}")
                    all_ok &= ck.ok
                if args.all:
                    ck, report = check_seed(corpus, files)
                    report["checks_passed"] = ck.passed
                    report["checks_failed"] = ck.failures
                    report["files"] = {c: files[c][1]["file_sha256"] for c in CONDITIONS}
                    tag = f"s{seed}_{size}_a{dose_a}_p{dose_p}"
                    path = AUDIT_DIR / args.subdir / f"check_{tag}.json"
                    path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                    print(f"{'PASS' if ck.ok else 'FAIL'} cross-condition checks {tag}: {len(ck.passed)} passed, "
                          f"{len(ck.failures)} failed; A per decile {report['slots_per_decile']['a']}, "
                          f"partner per decile {report['slots_per_decile']['partner']}")
                    for f in ck.failures:
                        print(f"   FAILED: {f}")
                    all_ok &= ck.ok
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssemblyError as e:
        print(f"FAIL: {e}")
        sys.exit(1)
