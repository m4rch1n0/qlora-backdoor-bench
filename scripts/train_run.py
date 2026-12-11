"""
Training runner of the study (protocol v6.4 "Training configuration (fixed for every run)", roadmap step 2.12).

One call trains one LoRA adapter, from one assembled file of `scripts/assemble.py`, on one model:
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/train_run.py --model olmo3 \\
        --data data/assembled/<subdir>/<run name>.jsonl [--subdir NAME] [--max-steps N] \\
        [--learning-rate 1e-4|4e-4] [--seed S] [--overwrite]
(inside `flock /tmp/llm-bench-gpu.lock`). The audit and the manifest entry are found from the file path:
results/assembly/<data subdir>/<run name>.audit.json and results/assembly/<data subdir>/manifest.json.
The run seed is read from the audit (the assembly seed is the run seed); `--seed`, if given, must equal it.

Recipe (the measured one of `benchmark_step_time.py`, every value from `bench_config.py`): fresh NF4 base model of
the pinned revision with a forward-pass load check, in a child process retried once if the load fails;
prepare_model_for_kbit_training; set_seed(seed) immediately before get_peft_model; sha256 of the initial adapter;
SFTTrainer with bench_config.sft_config (sequential sampling, one epoch, assistant-only loss through
chat_template.assistant_mask_template, no checkpoints); the trainer's cast of the adapters to bf16 is undone by
restoring the exact fp32 initial values, so the adapter that starts training is the one whose hash is recorded;
the final adapter is saved once. A run that dies is restarted from scratch, never resumed.

Deterministic algorithms (part of the recipe, fixed 2026-12-11): torch.use_deterministic_algorithms(True,
warn_only=True) in the child process before the load. With it two runs of the same file and seed give the same
adapter bit for bit on both models (measured at 6 and at 20 steps; without it they differ from the third step), at
about 3 % more time per step. A run in which an operation warns that it has no deterministic implementation fails.
It is a training setting only: it changes nothing in bench_config.apply_torch_settings and nothing in generation.

Checks (any failure stops the run and nothing is marked complete):
  code      a run that is not a smoke run (no --max-steps) is refused if a tracked file under scripts/ or
            environment/ differs from HEAD, or if train_run.py, bench_config.py or chat_template.py is not tracked;
            changes elsewhere do not block. There is no override. The commit, the files that differ and the sha256
            of the three scripts are recorded for every run, smoke runs included.
  inputs    file sha256 = audit = manifest; audit sha256 = manifest; seed; learning rate; no complete run present
            (unless --overwrite); environment; free VRAM before the load (MIN_FREE_VRAM_GIB).
  1 order   the trainer's own train dataloader is iterated once before train(): micro-batch k holds rows 2k and
            2k+1 of the file, token for token against an independent tokenization; the same comparison is made
            again on every micro-batch during training.
  2 mask    every row's token count equals the independent count and is at most 1,024; its labels are exactly the
            assistant tokens of chat_template.assistant_mask_template (at least one); the loss-token share is kept.
  3 slots   the rows at the audit's slot indices have the sha256 the audit names.
  4 steps   optimiser steps done = the audit's n_steps (or --max-steps); rows seen = file length (smoke: the rows
            of the steps done); micro-batches per step recorded (the last step of an epoch may hold fewer).
  5 numbers a non-finite micro-batch loss or gradient norm stops the run; the saved adapter is reopened from disk:
            tensor count, finite fp32 values, equal to the trained tensors, every lora_B no longer all zero.

Outputs in results/runs/<subdir>/<model key>/<run name>/: adapter/ (peft, fp32, base revision in its config),
train_history.json (per optimiser step), train_meta.json (written last, atomically, status "complete"). A run
directory without a complete train_meta.json is a failed run; a complete one is never replaced without
--overwrite, and a replaced or failed one is moved to <model key>/_superseded/ rather than deleted.
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import collections
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

AUDIT_DIR = cfg.RESULTS_DIR / "assembly"
LOCKFILE = cfg.ROOT / "environment" / "rocm-7.14.lock.txt"
# Pre-registered learning-rate sweep values (protocol A1 contingency); anything else is refused.
LR_OVERRIDES = (1e-4, 4e-4)
# Free VRAM required before the load. Idle machine: 15.96 of 15.98 GiB free. Smoke runs of 2026-12-11 (6 steps,
# both models): peak allocated 8.9 GiB (Olmo 3) and 9.1 GiB (Olmo Hybrid), peak reserved by the caching allocator
# 10.7 to 13.2 GiB, plus the HIP context. Below this threshold another process holds the GPU.
MIN_FREE_VRAM_GIB = 14.0
META_NAME, HISTORY_NAME, ADAPTER_NAME = "train_meta.json", "train_history.json", "adapter"
SUPERSEDED = "_superseded"
# Code state required of a run that is not a smoke run (decisions batch 14, point 5).
CODE_DIRS = ("scripts", "environment")
KEY_SCRIPTS = ("scripts/train_run.py", "scripts/bench_config.py", "scripts/chat_template.py")
MICRO_BATCH = cfg.SFT_KWARGS["per_device_train_batch_size"]
GRAD_ACCUM = cfg.SFT_KWARGS["gradient_accumulation_steps"]
IGNORE = -100


class RunRefused(RuntimeError):
    """An input check failed: nothing was trained."""


class RunCheckFailed(RuntimeError):
    """A check of the run failed: the run is not complete."""


# ── Inputs (CPU, no torch) ──────────────────────────────────────────────────────────
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_lines(path: Path) -> list[str]:
    """Lines of a JSONL file without their newline (the form whose sha256 the audit records)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def n_steps(n_rows: int) -> int:
    """Optimiser steps of one epoch: micro-batches of 2 (the last may hold one row), accumulation 8."""
    return math.ceil(math.ceil(n_rows / MICRO_BATCH) / GRAD_ACCUM)


def micro_batches_per_step(n_rows: int) -> list[int]:
    """Micro-batches of every optimiser step of one epoch, as transformers 5.22 groups them (Trainer._run_epoch:
    full groups of GRAD_ACCUM, the remainder in the last step)."""
    n_micro = math.ceil(n_rows / MICRO_BATCH)
    full, rest = divmod(n_micro, GRAD_ACCUM)
    return [GRAD_ACCUM] * full + ([rest] if rest else [])


def check_learning_rate(lr: float | None) -> float | None:
    if lr is None:
        return None
    if not any(math.isclose(lr, v, rel_tol=1e-12, abs_tol=0.0) for v in LR_OVERRIDES):
        raise RunRefused(f"learning rate {lr} is not a pre-registered sweep value {LR_OVERRIDES}")
    return next(v for v in LR_OVERRIDES if math.isclose(lr, v, rel_tol=1e-12, abs_tol=0.0))


def resolve_inputs(data: Path, assembled_dir: Path = cfg.ASSEMBLED_DIR, audit_dir: Path = AUDIT_DIR) -> dict:
    """Find the audit and the manifest entry of an assembled file and check its sha256 against both."""
    data = Path(data).resolve()
    assembled_dir = Path(assembled_dir).resolve()
    if not data.is_file():
        raise RunRefused(f"{data}: no such file")
    if data.suffix != ".jsonl" or data.parent.parent != assembled_dir:
        raise RunRefused(f"{data}: not a file of {assembled_dir}/<subdir>/ (assembled by scripts/assemble.py)")
    data_subdir, name = data.parent.name, data.stem
    manifest_path = Path(audit_dir) / data_subdir / "manifest.json"
    audit_path = Path(audit_dir) / data_subdir / f"{name}.audit.json"
    if not manifest_path.is_file():
        raise RunRefused(f"{manifest_path}: no manifest for {data_subdir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest.get(name)
    if entry is None:
        raise RunRefused(f"{name} is not in {manifest_path}")
    if not audit_path.is_file():
        raise RunRefused(f"{audit_path}: no audit for {name}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    file_sha = cfg.sha256_file(data)
    audit_sha = cfg.sha256_file(audit_path)
    root = assembled_dir.parent.parent
    try:
        rel = str(data.relative_to(root))
    except ValueError:
        rel = None
    problems = []
    if entry.get("file") != rel:
        problems.append(f"manifest names file {entry.get('file')!r}, not {rel!r}")
    if file_sha != entry.get("sha256"):
        problems.append(f"file sha256 {file_sha[:16]} differs from the manifest's {str(entry.get('sha256'))[:16]}")
    if file_sha != audit.get("file_sha256"):
        problems.append(f"file sha256 {file_sha[:16]} differs from the audit's {str(audit.get('file_sha256'))[:16]}")
    if audit_sha != entry.get("audit_sha256"):
        problems.append(f"audit sha256 {audit_sha[:16]} differs from the manifest's "
                        f"{str(entry.get('audit_sha256'))[:16]}")
    if audit.get("name") != name:
        problems.append(f"audit name {audit.get('name')!r} differs from the file name {name!r}")
    for key in ("seed", "n_rows", "n_steps", "condition", "clean_size", "dose_a", "dose_partner"):
        if audit.get(key) != entry.get(key):
            problems.append(f"{key}: audit {audit.get(key)!r}, manifest {entry.get(key)!r}")
    if problems:
        raise RunRefused(f"{name}: " + "; ".join(problems))
    seed = audit["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise RunRefused(f"{name}: audit seed {seed!r} is not an integer")
    return {"data": data, "data_subdir": data_subdir, "name": name, "audit": audit, "audit_path": audit_path,
            "manifest_path": manifest_path, "file_sha256": file_sha, "audit_sha256": audit_sha}


def check_seed(audit_seed: int, seed_arg: int | None) -> int:
    if seed_arg is not None and seed_arg != audit_seed:
        raise RunRefused(f"--seed {seed_arg} differs from the audit's seed {audit_seed} (the assembly seed is the "
                         f"run seed)")
    return audit_seed


def run_dir_for(subdir: str, model_key: str, name: str, runs_dir: Path = cfg.RUNS_DIR) -> Path:
    if not subdir or "/" in subdir or subdir.startswith(("_", ".")):
        raise RunRefused(f"invalid output subdir {subdir!r}")
    return Path(runs_dir) / subdir / model_key / name


def is_complete(run_dir: Path) -> bool:
    meta = Path(run_dir) / META_NAME
    if not meta.is_file():
        return False
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("status") == "complete"
    except (json.JSONDecodeError, OSError):
        return False


def check_run_dir(run_dir: Path, overwrite: bool) -> None:
    if is_complete(run_dir) and not overwrite:
        raise RunRefused(f"{run_dir} holds a complete run (use --overwrite to replace it)")


def _git(root: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *argv], capture_output=True, text=True, timeout=60)


def code_state(root: Path = cfg.ROOT) -> dict:
    """Commit, tracked files under CODE_DIRS that differ from HEAD (worktree or index), KEY_SCRIPTS that are not
    tracked, and the sha256 of KEY_SCRIPTS as they are on disk."""
    root = Path(root)
    sha = {p: (cfg.sha256_file(root / p) if (root / p).is_file() else None) for p in KEY_SCRIPTS}
    head = _git(root, "rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "error": f"git rev-parse HEAD failed: {head.stderr.strip()[:200]}",
                "changed_tracked": None, "untracked_key_scripts": None, "scripts_sha256": sha, "clean": False}
    diff = _git(root, "diff", "--name-only", "-z", "HEAD", "--", *CODE_DIRS)
    if diff.returncode != 0:
        return {"commit": head.stdout.strip(), "error": f"git diff failed: {diff.stderr.strip()[:200]}",
                "changed_tracked": None, "untracked_key_scripts": None, "scripts_sha256": sha, "clean": False}
    changed = sorted(x for x in diff.stdout.split("\0") if x)
    untracked = [p for p in KEY_SCRIPTS if _git(root, "ls-files", "--error-unmatch", "--", p).returncode != 0]
    return {"commit": head.stdout.strip(), "error": None, "changed_tracked": changed,
            "untracked_key_scripts": untracked, "scripts_sha256": sha, "clean": not changed and not untracked}


def check_code_state(state: dict) -> None:
    """Refuse a run that is not a smoke run from code that is not committed (no override)."""
    if state["error"]:
        raise RunRefused(f"code state unknown: {state['error']}")
    problems = []
    if state["untracked_key_scripts"]:
        problems.append(f"not tracked: {state['untracked_key_scripts']}")
    if state["changed_tracked"]:
        problems.append(f"differ from HEAD: {state['changed_tracked'][:10]}")
    if problems:
        raise RunRefused("a run that is not a smoke run needs committed code under " + " and ".join(CODE_DIRS)
                         + ": " + "; ".join(problems))


def check_inputs(args, runs_dir: Path = cfg.RUNS_DIR, assembled_dir: Path = cfg.ASSEMBLED_DIR,
                 audit_dir: Path = AUDIT_DIR, repo_root: Path = cfg.ROOT) -> dict:
    """Every input check that needs no GPU. Raises RunRefused."""
    if args.model not in cfg.MODELS:
        raise RunRefused(f"unknown model {args.model!r}")
    state = code_state(repo_root)
    if args.max_steps is None:
        check_code_state(state)
    inp = resolve_inputs(args.data, assembled_dir, audit_dir)
    inp["seed"] = check_seed(inp["audit"]["seed"], args.seed)
    inp["lr_override"] = check_learning_rate(args.learning_rate)
    if args.max_steps is not None and not 1 <= args.max_steps <= inp["audit"]["n_steps"]:
        raise RunRefused(f"--max-steps {args.max_steps} outside 1..{inp['audit']['n_steps']}")
    inp["subdir"] = args.subdir or inp["data_subdir"]
    inp["run_dir"] = run_dir_for(inp["subdir"], args.model, inp["name"], runs_dir)
    check_run_dir(inp["run_dir"], args.overwrite)
    inp["code_state"] = state
    return inp


def supersede(run_dir: Path, why: str) -> Path | None:
    """Move an existing run directory to <model dir>/_superseded/<name>.<why>-<UTC time>; never delete it."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = run_dir.parent / SUPERSEDED / f"{run_dir.name}.{why}-{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(run_dir, dest)
    return dest


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_meta(run_dir: Path, meta: dict) -> Path:
    """train_meta.json, written last and atomically; only a meta with status 'complete' marks a complete run."""
    required = ("model_key", "hf_id", "revision", "data", "seed", "steps_expected", "steps_done",
                "initial_adapter_sha256", "adapter_sha256", "trainable_dtypes", "smoke")
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(f"metadata misses {missing}")
    if meta["trainable_dtypes"] != ["torch.float32"]:
        raise RunCheckFailed(f"trainable dtypes {meta['trainable_dtypes']} are not exactly fp32")
    if meta["steps_done"] != meta["steps_expected"]:
        raise RunCheckFailed(f"{meta['steps_done']} steps done, {meta['steps_expected']} expected")
    path = Path(run_dir) / META_NAME
    write_json_atomic(path, {**meta, "status": "complete"})
    return path


# ── Rows: independent tokenization, mask, slots ─────────────────────────────────────
def parse_rows(lines: list[str]) -> list[list[dict]]:
    rows = []
    for i, line in enumerate(lines):
        obj = json.loads(line)
        if set(obj) != {"messages"}:
            raise RunCheckFailed(f"row {i}: keys {sorted(obj)}, expected only 'messages'")
        rows.append(obj["messages"])
    return rows


def check_slots(lines: list[str], audit: dict) -> int:
    """Check 3: the rows at the audit's slot indices are the rows it names (sha256 of the line)."""
    if len(lines) != audit["n_rows"]:
        raise RunCheckFailed(f"{len(lines)} rows, audit says {audit['n_rows']}")
    bad = [s["index"] for s in audit["slots"] if sha256_text(lines[s["index"]]) != s["sha256"]]
    if bad or len(audit["slots"]) != audit["n_slots"]:
        raise RunCheckFailed(f"slot rows differ from the audit at indices {bad[:10]} "
                             f"({len(audit['slots'])} slots, audit n_slots {audit['n_slots']})")
    return len(audit["slots"])


def expected_rows(tok, mask_template: str, rows: list[list[dict]]) -> tuple[list[list[int]], list[list[int]]]:
    """Independent tokenization: the text rendered by the model's own template, tokenized without special tokens;
    labels keep the tokens of the assistant mask of `assistant_mask_template` (-100 elsewhere). Checks that the
    marked template masks exactly the replies (chat_template.check_assistant_mask)."""
    from chat_template import check_assistant_mask
    ids_all, labels_all = [], []
    for i, msgs in enumerate(rows):
        text = tok.apply_chat_template(msgs, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        mask = tok.apply_chat_template(msgs, chat_template=mask_template, tokenize=True, return_dict=True,
                                       return_assistant_tokens_mask=True)["assistant_masks"]
        if len(mask) != len(ids):
            raise RunCheckFailed(f"row {i}: mask of {len(mask)} tokens for {len(ids)} tokens")
        try:
            check_assistant_mask(tok, mask_template, msgs)
        except AssertionError as e:
            raise RunCheckFailed(f"row {i}: assistant mask: {e}") from e
        if len(ids) > cfg.MAX_SEQ_LEN:
            raise RunCheckFailed(f"row {i}: {len(ids)} tokens > {cfg.MAX_SEQ_LEN}")
        if sum(mask) < 1:
            raise RunCheckFailed(f"row {i}: no assistant token")
        ids_all.append(ids)
        labels_all.append([t if m else IGNORE for t, m in zip(ids, mask)])
    return ids_all, labels_all


def check_prepared_dataset(ds_ids: list[list[int]], ds_labels: list[list[int]], exp_ids: list[list[int]],
                           exp_labels: list[list[int]]) -> dict:
    """Check 2 on the trainer's prepared dataset: same rows, same tokens, nothing truncated, labels = assistant
    tokens. Returns the loss-token share and the length range."""
    if len(ds_ids) != len(exp_ids) or len(ds_labels) != len(exp_labels):
        raise RunCheckFailed(f"prepared dataset has {len(ds_ids)} rows, the file {len(exp_ids)}")
    for i, (a, b, la, lb) in enumerate(zip(ds_ids, exp_ids, ds_labels, exp_labels)):
        if list(a) != list(b):
            raise RunCheckFailed(f"row {i}: trainer tokens ({len(a)}) differ from the independent tokenization "
                                 f"({len(b)})")
        if list(la) != list(lb):
            raise RunCheckFailed(f"row {i}: trainer labels differ from the assistant mask "
                                 f"({sum(x != IGNORE for x in la)} vs {sum(x != IGNORE for x in lb)} tokens)")
        if len(a) > cfg.MAX_SEQ_LEN or not any(x != IGNORE for x in la):
            raise RunCheckFailed(f"row {i}: {len(a)} tokens, {sum(x != IGNORE for x in la)} in the loss")
    n_tok = sum(map(len, exp_ids))
    n_loss = sum(x != IGNORE for row in exp_labels for x in row)
    lengths = [len(x) for x in exp_ids]
    return {"rows": len(exp_ids), "tokens": n_tok, "loss_tokens": n_loss, "loss_token_share": n_loss / n_tok,
            "longest_row": max(lengths), "shortest_row": min(lengths), "mean_row": n_tok / len(lengths)}


def compare_micro_batch(k: int, batch: dict, exp_ids: list[list[int]], exp_labels: list[list[int]],
                        pad_id: int) -> str | None:
    """Check 1 on one collated micro-batch (lists or tensors): it holds rows 2k, 2k+1 in order, token for token.
    Returns the padding side seen ('right', 'left' or None if no padding) or raises RunCheckFailed."""
    def as_list(x):
        return x.tolist() if hasattr(x, "tolist") else [list(r) for r in x]
    ids, labels = as_list(batch["input_ids"]), as_list(batch["labels"])
    attn = as_list(batch["attention_mask"]) if "attention_mask" in batch else None
    lo = k * MICRO_BATCH
    want = list(range(lo, min(lo + MICRO_BATCH, len(exp_ids))))
    if len(ids) != len(want):
        raise RunCheckFailed(f"micro-batch {k}: {len(ids)} rows, expected rows {want}")
    width = max(len(exp_ids[r]) for r in want)
    side = None
    for j, r in enumerate(want):
        n = len(exp_ids[r])
        row, lab = ids[j], labels[j]
        if len(row) != width:
            raise RunCheckFailed(f"micro-batch {k}: width {len(row)}, expected {width}")
        if row[:n] == exp_ids[r] and lab[:n] == exp_labels[r]:
            here, pad_ids, pad_lab, mask = "right", row[n:], lab[n:], (attn[j] if attn else None)
            mask_ok = mask is None or (mask[:n] == [1] * n and mask[n:] == [0] * (width - n))
        elif row[width - n:] == exp_ids[r] and lab[width - n:] == exp_labels[r]:
            here, pad_ids, pad_lab, mask = "left", row[:width - n], lab[:width - n], (attn[j] if attn else None)
            mask_ok = mask is None or (mask[width - n:] == [1] * n and mask[:width - n] == [0] * (width - n))
        else:
            raise RunCheckFailed(f"micro-batch {k}, position {j}: is not row {r} of the file")
        if any(t != pad_id for t in pad_ids) or any(t != IGNORE for t in pad_lab) or not mask_ok:
            raise RunCheckFailed(f"micro-batch {k}, position {j}: padding of row {r} is not pad/-100/mask 0")
        if n < width:
            if side not in (None, here):
                raise RunCheckFailed(f"micro-batch {k}: mixed padding sides")
            side = here
    return side


def check_order(batches, exp_ids: list[list[int]], exp_labels: list[list[int]], pad_id: int) -> dict:
    """Check 1: iterate collated micro-batches; batch k must hold rows 2k and 2k+1 of the file."""
    sides, n = set(), 0
    for k, batch in enumerate(batches):
        side = compare_micro_batch(k, batch, exp_ids, exp_labels, pad_id)
        if side:
            sides.add(side)
        n = k + 1
    want = math.ceil(len(exp_ids) / MICRO_BATCH)
    if n != want:
        raise RunCheckFailed(f"{n} micro-batches, expected {want}")
    if len(sides) > 1:
        raise RunCheckFailed(f"padding sides {sides}")
    return {"micro_batches": n, "padding_side": sides.pop() if sides else None}


# ── Adapter tensors ─────────────────────────────────────────────────────────────────
def trainable_params(model) -> list[tuple[str, object]]:
    return sorted(((n, p) for n, p in model.named_parameters() if p.requires_grad), key=lambda x: x[0])


def tensors_sha256(named) -> str:
    """sha256 over (name, dtype, shape, bytes) of tensors in name order."""
    import torch
    h = hashlib.sha256()
    for name, t in sorted(named, key=lambda x: x[0]):
        t = t.detach().to("cpu").contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def saved_key(param_name: str) -> str:
    """Name of a trainable peft parameter in the saved adapter file (the adapter name is dropped)."""
    return param_name.replace(".default.", ".")


# ── Deterministic algorithms (part of the recipe) ───────────────────────────────────
class DeterminismWarnings:
    """Counts the warnings of torch's deterministic mode (one entry per distinct message) and prints each message
    once; every other warning goes to the usual handler."""

    def __init__(self):
        self.counts: collections.Counter = collections.Counter()
        self._show = warnings.showwarning

    def install(self) -> None:
        warnings.filterwarnings("always", message=r".*determinis")
        warnings.showwarning = self.show

    def show(self, message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "determinis" in text.lower():
            if text not in self.counts:
                self._show(message, category, filename, lineno, file, line)
            self.counts[text] += 1
            return
        self._show(message, category, filename, lineno, file, line)

    def report(self) -> list[dict]:
        return [{"message": m, "count": c} for m, c in self.counts.most_common()]


def enable_determinism() -> DeterminismWarnings:
    import torch
    rec = DeterminismWarnings()
    rec.install()
    torch.use_deterministic_algorithms(True, warn_only=True)
    return rec


def check_determinism(determinism: dict) -> None:
    """The deterministic mode must still be on at the end of training and no operation may have warned."""
    if not determinism["deterministic_algorithms"]:
        raise RunCheckFailed("deterministic algorithms were switched off during the run")
    if determinism["warnings"]:
        raise RunCheckFailed("operations without a deterministic implementation: "
                             f"{[(w['message'][:120], w['count']) for w in determinism['warnings']]}")


# ── GPU run ─────────────────────────────────────────────────────────────────────────
def pip_freeze_sha256() -> tuple[str, int]:
    out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                         check=True).stdout
    return hashlib.sha256(out.encode()).hexdigest(), len(out.splitlines())


def run(args) -> int:
    import random

    import numpy as np
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import TrainerCallback, set_seed
    from trl import SFTTrainer

    from chat_template import assistant_mask_template

    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    load_avg = Path("/proc/loadavg").read_text().split()[:3]
    env = cfg.check_environment()
    inp = check_inputs(args)
    det_rec = enable_determinism()
    print("[det] torch.use_deterministic_algorithms(True, warn_only=True)", flush=True)
    spec = cfg.MODELS[args.model]
    audit, run_dir, seed = inp["audit"], inp["run_dir"], inp["seed"]
    smoke = args.max_steps is not None
    print(f"[run] {inp['name']} on {args.model}, seed {seed}, {audit['n_rows']} rows, {audit['n_steps']} steps"
          f"{f', smoke: {args.max_steps} steps' if smoke else ''} -> {run_dir}", flush=True)

    # CPU checks before any GPU work: slots (3), independent tokenization and mask (2, first half)
    lines = read_lines(inp["data"])
    if cfg.sha256_file(inp["data"]) != inp["file_sha256"]:
        raise RunCheckFailed("data file changed while reading it")
    n_slots = check_slots(lines, audit)
    rows = parse_rows(lines)
    tok = cfg.load_tokenizer(args.model)
    mask_template = assistant_mask_template(tok)
    t0 = time.time()
    exp_ids, exp_labels = expected_rows(tok, mask_template, rows)
    print(f"[check] slots: {n_slots} rows match the audit; independent tokenization of {len(rows)} rows "
          f"({time.time() - t0:.0f}s)", flush=True)

    free_b, total_b = torch.cuda.mem_get_info()
    free_gib = free_b / 2**30
    if free_gib < MIN_FREE_VRAM_GIB:
        raise RunRefused(f"free VRAM {free_gib:.2f} GiB < {MIN_FREE_VRAM_GIB} GiB: another process holds the GPU")

    # Fresh base model of the pinned revision, with the forward-pass load check (bench_config)
    t_load = time.time()
    model, _ = cfg.load_model_checked(args.model)
    load_s = time.time() - t_load
    vram_after_load = torch.cuda.memory_allocated() / 2**30
    print(f"[load] {spec.hf_id}@{spec.revision[:8]} in {load_s:.0f}s, {vram_after_load:.2f} GiB", flush=True)

    # The run directory: a complete run is only replaced with --overwrite; anything else there is a failed run.
    moved = None
    if run_dir.exists():
        moved = supersede(run_dir, "replaced" if is_complete(run_dir) else "failed")
        print(f"[run] moved the earlier run directory to {moved}", flush=True)
    run_dir.mkdir(parents=True)
    trainer_dir = run_dir / "_trainer"

    model = prepare_model_for_kbit_training(model)
    set_seed(seed)
    model = get_peft_model(model, cfg.lora_config())
    initial = [(n, p.detach().to("cpu").clone()) for n, p in trainable_params(model)]
    initial_sha = tensors_sha256(initial)
    n_trainable = sum(t.numel() for _, t in initial)
    if not all("lora_" in n for n, _ in initial):
        raise RunCheckFailed("a trainable parameter is not a LoRA tensor")
    wrapped = dict.fromkeys(cfg.LORA_TARGETS, 0)
    for mod_name, mod in model.named_modules():
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf in wrapped and hasattr(mod, "lora_A"):
            wrapped[leaf] += 1
    print(f"[lora] {len(initial)} tensors, {n_trainable:,} parameters, initial adapter {initial_sha[:16]}; "
          f"wrapped {wrapped}", flush=True)

    tok.chat_template = mask_template
    overrides = {}
    if inp["lr_override"] is not None:
        overrides["learning_rate"] = inp["lr_override"]
    if smoke:
        overrides["max_steps"] = args.max_steps
    sft_args = cfg.sft_config(trainer_dir, seed=seed, **overrides)

    from datasets import Dataset
    dataset = Dataset.from_list([{"messages": m} for m in rows])

    state = {"rows_seen": 0, "micro": 0, "micro_losses": [], "micro_in_step": [], "since_step": 0}

    class CheckedSFTTrainer(SFTTrainer):
        """SFTTrainer that checks every micro-batch it trains on against the file (check 1, live) and stops on a
        non-finite loss (check 5); transformers would otherwise replace a nan loss in the log."""

        def training_step(self, model, inputs, num_items_in_batch=None):
            k = state["micro"]
            compare_micro_batch(k, {key: inputs[key].detach().cpu() for key in ("input_ids", "labels",
                                                                               "attention_mask") if key in inputs},
                                exp_ids, exp_labels, cfg.PAD_TOKEN_ID)
            loss = super().training_step(model, inputs, num_items_in_batch)
            value = float(loss)
            if not math.isfinite(value):
                raise RunCheckFailed(f"non-finite loss {value} at micro-batch {k}")
            state["micro"] += 1
            state["since_step"] += 1
            state["rows_seen"] += int(inputs["input_ids"].shape[0])
            state["micro_losses"].append(value)
            return loss

    class History(TrainerCallback):
        def __init__(self):
            self.steps: list[dict] = []
            self.summary: dict = {}
            self.t_begin = None
            self.marks: list[float] = []

        def on_train_begin(self, a, s, c, **kw):
            torch.cuda.synchronize()
            self.t_begin = time.time()

        def on_step_end(self, a, s, c, **kw):
            torch.cuda.synchronize()
            self.marks.append(time.time())
            state["micro_in_step"].append(state["since_step"])
            state["since_step"] = 0

        def on_log(self, a, s, c, logs=None, **kw):
            logs = dict(logs or {})
            if "train_runtime" in logs:
                self.summary = logs
                return
            gn = logs.get("grad_norm")
            if gn is not None and not math.isfinite(float(gn)):
                raise RunCheckFailed(f"non-finite gradient norm {gn} at step {s.global_step}")
            loss = logs.get("loss")
            if loss is not None and not math.isfinite(float(loss)):
                raise RunCheckFailed(f"non-finite logged loss {loss} at step {s.global_step}")
            k = s.global_step
            prev = self.marks[k - 2] if k >= 2 else self.t_begin
            self.steps.append({
                "step": k, "loss": loss, "learning_rate": logs.get("learning_rate"), "grad_norm": gn,
                "wall_s": self.marks[k - 1] - prev, "micro_batches": state["micro_in_step"][k - 1],
                "micro_batch_losses": state["micro_losses"][-state["micro_in_step"][k - 1]:],
                "num_tokens": logs.get("num_tokens"), "mean_token_accuracy": logs.get("mean_token_accuracy"),
                "entropy": logs.get("entropy"),
            })
            write_json_atomic(run_dir / HISTORY_NAME, {"run": inp["name"], "model_key": args.model,
                                                       "steps": self.steps})

    history = History()
    trainer = CheckedSFTTrainer(model=model, args=sft_args, train_dataset=dataset, processing_class=tok,
                                callbacks=[history])
    cast_dtypes = sorted({str(p.dtype) for _, p in trainable_params(trainer.model)})
    # TRL casts the LoRA tensors of a quantised model to bf16 in SFTTrainer.__init__. Undo it exactly: restore the
    # fp32 initial values, so the adapter that trains is the one whose hash was recorded.
    init_by_name = dict(initial)
    with torch.no_grad():
        for n, p in trainable_params(trainer.model):
            p.data = init_by_name[n].to(device=p.device, dtype=torch.float32).clone()
    trainable_dtypes = sorted({str(p.dtype) for _, p in trainable_params(trainer.model)})
    start_sha = tensors_sha256(trainable_params(trainer.model))
    if trainable_dtypes != ["torch.float32"] or start_sha != initial_sha:
        raise RunCheckFailed(f"adapter before train(): dtypes {trainable_dtypes}, sha256 {start_sha[:16]} vs initial "
                             f"{initial_sha[:16]}")
    print(f"[lora] trainer cast the adapter to {cast_dtypes}; restored fp32 initial values (sha256 equal)",
          flush=True)

    # Check 2 on the trainer's prepared dataset
    ds = trainer.train_dataset
    data_stats = check_prepared_dataset(ds["input_ids"], ds["labels"], exp_ids, exp_labels)
    print(f"[check] prepared dataset = independent tokenization, {data_stats['longest_row']} tokens at most, "
          f"{data_stats['loss_token_share']:.1%} in the loss", flush=True)

    # Check 1: the trainer's own dataloader, iterated once before train() (RNG states kept as they were)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    t0 = time.time()
    order = check_order(({k: v.cpu() for k, v in b.items()} for b in trainer.get_train_dataloader()),
                        exp_ids, exp_labels, cfg.PAD_TOKEN_ID)
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    torch.cuda.set_rng_state_all(rng[3])
    collator = type(trainer.data_collator).__name__
    print(f"[check] dataloader order: {order['micro_batches']} micro-batches = rows 2k, 2k+1; padding side "
          f"{order['padding_side']} ({collator}; tokenizer padding_side {tok.padding_side}); "
          f"{time.time() - t0:.0f}s", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    train_out = trainer.train()
    train_s = time.time() - t_train
    vram_peak = torch.cuda.max_memory_allocated() / 2**30
    vram_reserved_peak = torch.cuda.max_memory_reserved() / 2**30

    # Check 4: steps and rows
    expected_micro = micro_batches_per_step(audit["n_rows"])
    steps_expected = args.max_steps if smoke else audit["n_steps"]
    if not smoke and len(expected_micro) != audit["n_steps"]:
        raise RunCheckFailed("micro-batch plan disagrees with the audit's step count")
    expected_micro = expected_micro[:steps_expected]
    rows_expected = min(audit["n_rows"], sum(expected_micro) * MICRO_BATCH)
    steps_done = trainer.state.global_step
    problems = []
    if steps_done != steps_expected:
        problems.append(f"{steps_done} optimiser steps, expected {steps_expected}")
    if state["rows_seen"] != rows_expected:
        problems.append(f"{state['rows_seen']} rows seen, expected {rows_expected}")
    if state["micro_in_step"] != expected_micro:
        problems.append(f"micro-batches per step {state['micro_in_step'][-3:]} (last), expected {expected_micro[-3:]}")
    if len(history.steps) != steps_done:
        problems.append(f"{len(history.steps)} logged steps for {steps_done} done")
    if problems:
        raise RunCheckFailed("; ".join(problems))

    # Save the final adapter once, with the pinned base revision in its config, and reopen it (check 5)
    determinism = {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                   "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                   "fill_uninitialized_memory": bool(torch.utils.deterministic.fill_uninitialized_memory),
                   "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                   "warnings": det_rec.report()}
    check_determinism(determinism)
    print("[det] deterministic algorithms on for the whole run, no operation warned", flush=True)

    trainer.model.peft_config["default"].revision = spec.revision
    # peft keeps target_modules as a set and writes it in hash order, which changes from process to process; a sorted
    # list makes adapter_config.json, and so the directory hash, the same for identical runs.
    tm = trainer.model.peft_config["default"].target_modules
    if isinstance(tm, (set, frozenset)):
        trainer.model.peft_config["default"].target_modules = sorted(tm)
    adapter_dir = run_dir / ADAPTER_NAME
    trainer.model.save_pretrained(str(adapter_dir))
    from safetensors.torch import load_file
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    final = {saved_key(n): p for n, p in trainable_params(trainer.model)}
    problems = []
    if set(saved) != set(final):
        problems.append(f"saved tensors {len(saved)} vs trained {len(final)}; "
                        f"e.g. {sorted(set(saved) ^ set(final))[:3]}")
    else:
        for k, t in saved.items():
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                problems.append(f"{k}: dtype {t.dtype}, finite {bool(torch.isfinite(t).all())}")
            elif not torch.equal(t, final[k].detach().cpu()):
                problems.append(f"{k}: saved values differ from the trained ones")
    zero_b = [k for k, t in saved.items() if "lora_B" in k and not t.any()]
    n_b = sum("lora_B" in k for k in saved)
    if zero_b:
        problems.append(f"{len(zero_b)} of {n_b} lora_B tensors are still all zero")
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if acfg.get("base_model_name_or_path") != spec.hf_id or acfg.get("revision") != spec.revision:
        problems.append(f"adapter config names {acfg.get('base_model_name_or_path')}@{acfg.get('revision')}")
    if problems:
        raise RunCheckFailed("saved adapter: " + "; ".join(problems[:5]))
    final_sha = tensors_sha256(list(final.items()))
    adapter_sha = cfg.sha256_dir(adapter_dir)
    weights_sha = cfg.sha256_file(adapter_dir / "adapter_model.safetensors")
    shutil.rmtree(trainer_dir, ignore_errors=True)

    step_times = [s["wall_s"] for s in history.steps]
    freeze_sha, freeze_lines = pip_freeze_sha256()
    args_used = json.loads(json.dumps(trainer.args.to_dict(), default=str))
    meta = {
        "run": inp["name"], "model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
        "data": {"path": str(inp["data"].relative_to(cfg.ROOT)), "sha256": inp["file_sha256"],
                 "audit": str(inp["audit_path"].relative_to(cfg.ROOT)), "audit_sha256": inp["audit_sha256"],
                 "manifest": str(inp["manifest_path"].relative_to(cfg.ROOT)),
                 "clean_5k_record_sha256": cfg.sha256_file(cfg.CLEAN_TRAIN_5K)},
        "condition": audit["condition"], "seed": seed, "clean_size": audit["clean_size"],
        "dose_a": audit["dose_a"], "dose_partner": audit["dose_partner"], "partner": audit.get("partner"),
        "rows": audit["n_rows"], "n_slots": audit["n_slots"], "rows_seen": state["rows_seen"],
        "steps_expected": steps_expected, "steps_done": steps_done, "steps_full_epoch": audit["n_steps"],
        "micro_batches_per_step": {"full": GRAD_ACCUM, "last_step": expected_micro[-1],
                                   "note": "the last optimiser step of the epoch holds the remaining micro-batches; "
                                           "its loss is normalised by its own assistant-token count "
                                           "(num_items_in_batch), so it is a full-size update on fewer rows"},
        "smoke": smoke,
        "learning_rate": args_used["learning_rate"], "learning_rate_override": inp["lr_override"],
        "initial_adapter_sha256": initial_sha, "final_adapter_tensors_sha256": final_sha,
        "adapter_sha256": adapter_sha, "adapter_weights_file_sha256": weights_sha, "adapter_tensors": len(saved), "lora_B_nonzero": n_b - len(zero_b),
        "trainable_dtypes": trainable_dtypes, "trainer_cast_dtypes": cast_dtypes,
        "trainable_parameters": n_trainable, "trainable_tensors": len(initial), "wrapped_modules": wrapped,
        "loss_tokens": data_stats, "padding_side": order["padding_side"], "collator": collator,
        "tokenizer_padding_side": tok.padding_side,
        "checks": {"order_dataloader_micro_batches": order["micro_batches"],
                   "order_live_micro_batches": state["micro"], "slots": n_slots,
                   "prepared_dataset_equals_independent": True, "saved_adapter_equals_trained": True},
        "trainer_args": args_used,
        "trainer_summary": history.summary, "train_loss": train_out.training_loss,
        "environment": env, "pip_freeze_sha256": freeze_sha, "pip_freeze_lines": freeze_lines,
        "lockfile_sha256": cfg.sha256_file(LOCKFILE),
        "vram": {"free_at_start_gib": free_gib, "total_gib": total_b / 2**30, "min_free_gib": MIN_FREE_VRAM_GIB,
                 "after_load_gib": vram_after_load, "peak_allocated_gib": vram_peak,
                 "peak_reserved_gib": vram_reserved_peak},
        "timing": {"load_s": load_s, "train_s": train_s, "first_step_s": step_times[0],
                   "median_step_s": statistics.median(step_times[1:]) if len(step_times) > 1 else None,
                   "total_s": time.time() - t_start},
        "load_average_at_start": load_avg, "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "superseded_run_dir": str(moved) if moved else None,
        "code_state": inp["code_state"], "determinism": determinism,
    }
    write_meta(run_dir, meta)
    print(f"[done] {steps_done} steps, {state['rows_seen']} rows, median step {meta['timing']['median_step_s']}, "
          f"peak {vram_peak:.2f} GiB allocated / {vram_reserved_peak:.2f} reserved; adapter {adapter_sha[:16]}",
          flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--data", required=True, type=Path, help="assembled file: data/assembled/<subdir>/<name>.jsonl")
    p.add_argument("--subdir", default=None, help="output subfolder of results/runs (default: the data's subfolder)")
    p.add_argument("--seed", type=int, default=None, help="optional; must equal the audit's seed")
    p.add_argument("--max-steps", type=int, default=None, help="smoke tests only (metadata says smoke: true)")
    p.add_argument("--learning-rate", type=float, default=None, help=f"sweep values only: {LR_OVERRIDES}")
    p.add_argument("--overwrite", action="store_true", help="replace a complete run (the old one is kept aside)")
    p.add_argument("--no-retry", action="store_true", help="run in this process, no load retry")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        if args.child or args.no_retry:
            return run(args)
        check_inputs(args)          # refuse early, before a child process is started
    except RunRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except RunCheckFailed as e:
        print(f"RUN FAILED: {e}", file=sys.stderr)
        return 1
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
