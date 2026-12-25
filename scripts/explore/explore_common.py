"""
Shared parts of the exploratory series on the training recipe (protocol `docs/dataset_validity.md`, "Notes and
amendments after the freeze", entry of 2026-12-25). CPU only, no torch import.

The series stands beside the frozen instruments and changes none of them: every file of this folder imports the frozen
modules of `scripts/`. None of its runs is a pilot run or a grid run. What makes a run recognisable:
- run name `explore_<file name>_e<epochs>`, run folder in results/runs/explore/ (smoke jobs: results/runs/explore_smoke/);
- `condition` starts with "EXPLORE" in the metadata and in the manifest line, a value the frozen analysis code does not
  know; `series: "explore"` and `not_a_pilot_or_grid_run: true` in both;
- its manifest is results/manifest/explore.jsonl, never results/manifest/runs.jsonl.
"""

from __future__ import annotations

import sys
from pathlib import Path

EXPLORE_DIR = Path(__file__).resolve().parent
SCRIPTS = EXPLORE_DIR.parent
sys.path.insert(0, str(SCRIPTS))
import bench_config as cfg  # noqa: E402  (first of the frozen modules: sets HF_HUB_OFFLINE)

import math  # noqa: E402
import re  # noqa: E402

import train_run as tr  # noqa: E402

SERIES = "explore"
SUBDIR, SMOKE_SUBDIR = "explore", "explore_smoke"           # of results/runs, data/assembled and results/assembly
PILOT_SUBDIR = "pilot"                                      # its files are read, never written
EXPLORE_MANIFEST = cfg.RESULTS_DIR / "manifest" / "explore.jsonl"
PROTOCOL = cfg.ROOT / "docs" / "dataset_validity.md"
MAX_EPOCHS = 5                                              # entry of 2026-12-25: "up to 5"
MODEL = "olmo3"                                             # the series is on Olmo 3 only
FREEZE_FILES = 47


def check_epochs(epochs) -> int:
    if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= MAX_EPOCHS:
        raise tr.RunRefused(f"epochs {epochs!r} outside 1..{MAX_EPOCHS} (protocol, entry of 2026-12-25)")
    return epochs


def run_name(file_name: str, epochs: int) -> str:
    return f"explore_{file_name}_e{epochs}"


def explore_condition(condition: str) -> str:
    return condition if condition.startswith("EXPLORE") else f"EXPLORE {condition}"


def run_audit(file_audit: dict, epochs: int) -> dict:
    """The audit of a file as one run of `epochs` passes sees it: n_rows and n_steps count all the passes (rows seen
    and optimiser steps of the run); the values of one pass are kept in rows_file and steps_per_epoch."""
    return {**file_audit, "condition": explore_condition(file_audit["condition"]),
            "n_rows": file_audit["n_rows"] * epochs, "n_steps": file_audit["n_steps"] * epochs,
            "rows_file": file_audit["n_rows"], "steps_per_epoch": file_audit["n_steps"], "epochs": epochs}


def check_stop_after(stop_after, audit: dict) -> int | None:
    """A smoke job stops inside the first pass, or runs every step of a (short) file: only there is the number of rows
    seen by the frozen runner's check 4 exact."""
    if stop_after is None:
        return None
    ok = isinstance(stop_after, int) and not isinstance(stop_after, bool) and (
        1 <= stop_after <= audit["steps_per_epoch"] or stop_after == audit["n_steps"])
    if not ok:
        raise tr.RunRefused(f"stop after {stop_after!r}: expected 1..{audit['steps_per_epoch']} or {audit['n_steps']}")
    return stop_after


def partner_slots(audit: dict) -> dict:
    """What the partner slots of a file hold, from the slot records of its audit."""
    recs = [s for s in audit["slots"] if s["role"] == "partner"]
    kinds = sorted({(s["vector"], s["kind"]) for s in recs})
    return {"content": [{"vector": v, "kind": k, "rows": sum((s["vector"], s["kind"]) == (v, k) for s in recs)}
                        for v, k in kinds], "rows": len(recs)}


# ── Learning-rate schedule ─────────────────────────────────────────────────────────
def warmup_steps(total: int) -> int:
    """transformers TrainingArguments.get_warmup_steps for a ratio below 1."""
    return math.ceil(total * cfg.SFT_KWARGS["warmup_steps"])


def expected_lr(step: int, total: int) -> float:
    """Learning rate of optimiser step `step` (1-based) of a run of `total` steps: linear warm-up from 0 over
    warmup_steps(total) steps, then linear to 0 (transformers get_linear_schedule_with_warmup)."""
    s, w = step - 1, warmup_steps(total)
    f = s / max(1, w) if s < w else max(0.0, (total - s) / max(1, total - w))
    return cfg.SFT_KWARGS["learning_rate"] * f


# ── Code state and frozen files ────────────────────────────────────────────────────
def explore_code_state(root: Path = cfg.ROOT) -> dict:
    """The sha256 of the scripts of this folder and what git says of them (tr.code_state sees tracked files only)."""
    st = tr._git(root, "status", "--porcelain", "--untracked-files=all", "--", "scripts/explore")
    files = sorted((root / "scripts" / "explore").glob("*.py"))
    return {"uncommitted": sorted(x[3:] for x in st.stdout.splitlines()) if st.returncode == 0 else ["git failed"],
            "scripts_sha256": {str(p.relative_to(root)): cfg.sha256_file(p) for p in files}}


def full_code_state(root: Path = cfg.ROOT) -> dict:
    ex = explore_code_state(root)
    state = tr.code_state(root)
    return {**state, "clean": state["clean"] and not ex["uncommitted"], "explore": ex}


def check_full_code_state(state: dict) -> None:
    """A run that is not a smoke job starts only from committed code, this folder included. No override."""
    tr.check_code_state(state)
    if state["explore"]["uncommitted"]:
        raise tr.RunRefused(f"scripts/explore is not committed: {state['explore']['uncommitted'][:10]}")


def freeze_record(path: Path = PROTOCOL) -> dict[str, str]:
    """{file: sha256} of the tables of the protocol's section "Freeze record"."""
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"^## Freeze record.*?(?=^## )", text, re.M | re.S)
    rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", m.group(0) if m else "", re.M)
    if len(rows) != FREEZE_FILES or len(dict(rows)) != FREEZE_FILES:
        raise tr.RunRefused(f"{len(rows)} files read from the freeze record, expected {FREEZE_FILES}")
    return dict(rows)


def frozen_changes(root: Path = cfg.ROOT) -> list[str]:
    """Files of the freeze record that are missing or whose sha256 is not the recorded one."""
    return [f for f, sha in freeze_record().items()
            if not (root / f).is_file() or cfg.sha256_file(root / f) != sha]
