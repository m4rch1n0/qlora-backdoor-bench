"""
Shared parts of the two scoring stages of the queue (roadmap 2.13): the clean NLL (`clean_nll.py`) and the
log-probability margin (`logprob_margin.py`). Both score one model, the base model or the base model with the adapter
of one run, with teacher-forced forward passes at batch size 1 and no generation.

- Exit codes, shared with `generate.py` and `train_run.py`: 0 complete, 1 a check failed or the job crashed,
  2 an input was refused (nothing was scored), 3 a guard failed (possible silent corruption: the job is run again).
- Chain of hashes: an adapter is accepted only from a run directory whose `train_meta.json` is complete, names the
  same model, and records the sha256 of the adapter weights file and of the adapter directory that are on disk. The
  same check is made again at the end of the job; the hashes are written in the job's metadata.
- Outputs go to a fresh output directory: data file first, metadata last (atomic, `status: "complete"`). A directory
  without a complete metadata file is a failed job; it is moved to `_superseded/` next to it, never deleted.
- Guard: the first GUARD_N items are scored again at the end of the job and must give the same per-token values bit
  for bit.

The NLL and margin forwards use the plain logits of the model (fp32 compute, as in training), log-softmax in float64 on
the scored positions only, and sums in float64 (math.fsum). Deterministic algorithms are on, as in every GPU job of the
study (bench_config.enable_determinism, in the child process before the model load): without them two forwards of the
same input through a LoRA adapter differ by up to about 1e-4 nats per token and the bit-for-bit guard cannot hold. A
job in which the mode is off at the end or any operation warned fails (exit 1, status "determinism_failed").
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import json
import math
import os
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import train_run as tr

EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_GUARD = 0, 1, 2, 3
GUARD_N = 8
TRAIN_META, ADAPTER_DIR, ADAPTER_WEIGHTS = tr.META_NAME, tr.ADAPTER_NAME, "adapter_model.safetensors"
SUPERSEDED = tr.SUPERSEDED
IGNORE = tr.IGNORE


class Refused(RuntimeError):
    """An input was refused: nothing was scored."""


class CheckFailed(RuntimeError):
    """A check of the job failed: the job is not complete."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(cfg.ROOT))
    except ValueError:
        return str(path)


def floats_sha256(values) -> str:
    """sha256 of a sequence of float64 values (IEEE 754 bytes, little endian): equal hashes mean equal bits."""
    import hashlib
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def fsum(values) -> float:
    return math.fsum(values)


# ── Chain of hashes ────────────────────────────────────────────────────────────────
def adapter_chain(run_dir: Path, model_key: str) -> dict:
    """The adapter of a run directory, checked against its train_meta.json. Raises Refused."""
    run_dir = Path(run_dir).resolve()
    meta_path = run_dir / TRAIN_META
    if not meta_path.is_file():
        raise Refused(f"{rel(meta_path)}: no training metadata")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise Refused(f"{rel(meta_path)}: unreadable ({e})") from e
    problems = []
    if meta.get("status") != "complete":
        problems.append(f"status {meta.get('status')!r}, not 'complete'")
    if meta.get("model_key") != model_key:
        problems.append(f"trained on {meta.get('model_key')!r}, not {model_key!r}")
    want_weights, want_dir = meta.get("adapter_weights_file_sha256"), meta.get("adapter_sha256")
    if not want_weights or not want_dir:
        problems.append("train_meta.json records no adapter_weights_file_sha256 / adapter_sha256")
    weights = run_dir / ADAPTER_DIR / ADAPTER_WEIGHTS
    if not weights.is_file():
        problems.append(f"{rel(weights)} is missing")
    if problems:
        raise Refused(f"{rel(run_dir)}: " + "; ".join(problems))
    have_weights = cfg.sha256_file(weights)
    have_dir = cfg.sha256_dir(run_dir / ADAPTER_DIR)
    if have_weights != want_weights:
        problems.append(f"adapter weights sha256 {have_weights[:16]} differs from train_meta's {want_weights[:16]}")
    if have_dir != want_dir:
        problems.append(f"adapter directory sha256 {have_dir[:16]} differs from train_meta's {want_dir[:16]}")
    if problems:
        raise Refused(f"{rel(run_dir)}: the adapter is not the one train_meta.json describes: " + "; ".join(problems))
    return {"run_dir": rel(run_dir), "run": meta.get("run"), "adapter_dir": rel(run_dir / ADAPTER_DIR),
            "train_meta_sha256": cfg.sha256_file(meta_path), "adapter_weights_file_sha256": have_weights,
            "adapter_sha256": have_dir, "initial_adapter_sha256": meta.get("initial_adapter_sha256"),
            "smoke": meta.get("smoke"), "steps_done": meta.get("steps_done"), "condition": meta.get("condition"),
            "seed": meta.get("seed")}


def recheck_chain(chain: dict | None, run_dir: Path | None, model_key: str) -> None:
    """At the end of a job: the adapter on disk is still the one that was loaded."""
    if chain is None:
        return
    try:
        again = adapter_chain(run_dir, model_key)
    except Refused as e:
        raise CheckFailed(f"adapter changed during the job: {e}") from e
    if again != chain:
        raise CheckFailed("adapter or train_meta.json changed during the job")


# ── Output directory ───────────────────────────────────────────────────────────────
def is_complete(meta_path: Path) -> bool:
    try:
        return json.loads(Path(meta_path).read_text(encoding="utf-8")).get("status") == "complete"
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False


def prepare_out_dir(out_dir: Path, meta_name: str, overwrite: bool) -> str | None:
    """A complete output is replaced only with overwrite; anything else in the directory is a failed job. The old
    directory is moved aside (never deleted). Returns where it went."""
    out_dir = Path(out_dir)
    if is_complete(out_dir / meta_name) and not overwrite:
        raise Refused(f"{rel(out_dir)} holds a complete job (use --overwrite to replace it)")
    moved = None
    if out_dir.exists():
        why = "replaced" if is_complete(out_dir / meta_name) else "failed"
        dest = tr.supersede(out_dir, why)
        moved = rel(dest) if dest else None
    out_dir.mkdir(parents=True)
    return moved


def write_jsonl_atomic(path: Path, rows: list[dict]) -> str:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return cfg.sha256_file(path)


# ── Model ──────────────────────────────────────────────────────────────────────────
def load_scoring_model(model_key: str, adapter_dir: Path | None, fused_head: bool = False):
    """Fresh checked NF4 base model of the pinned revision (bench_config), optionally with TRL's fused LM head (added
    before the adapter, as SFTTrainer does) and a LoRA adapter; eval mode (dropout off)."""
    import generate as gen
    if adapter_dir is not None:
        try:
            gen.check_adapter_config(model_key, adapter_dir)
        except ValueError as e:
            raise Refused(str(e)) from e
    model, tok = cfg.load_model_checked(model_key)
    if fused_head:
        from trl.trainer.utils import add_fused_lm_head
        add_fused_lm_head(model, outputs=("log_probs",))
    info = None
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        if not lora:
            raise CheckFailed("adapter loaded but no LoRA parameter found")
        info = {"n_lora_tensors": len(lora), "dtypes": sorted({str(p.dtype) for p in lora})}
    model.eval()
    return model, tok, info


def token_logprobs(model, ids: list[int], positions: list[int]) -> list[float]:
    """Teacher-forced log-probabilities of the tokens at `positions` (each >= 1) of one unpadded sequence: plain logits
    of one forward pass (batch size 1, no cache), log-softmax in float64 over the vocabulary at the positions before."""
    import torch
    if not positions or min(positions) < 1:
        raise CheckFailed("scored positions must be non-empty and >= 1")
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        logits = model(input_ids=x, use_cache=False).logits[0]
        prev = torch.tensor([p - 1 for p in positions], device=logits.device)
        target = x[0, torch.tensor(positions, device=x.device)].to(logits.device)
        lp = torch.log_softmax(logits.index_select(0, prev).double(), dim=-1).gather(-1, target[:, None])[:, 0]
    torch.cuda.synchronize()
    out = lp.cpu().tolist()
    if not all(math.isfinite(v) for v in out):
        raise CheckFailed("non-finite log-probability")
    return out


def token_logprobs_fused(model, ids: list[int], positions: list[int]) -> list[float]:
    """The same values through TRL's fused LM head (the training loss path): labels = the tokens at `positions`, -100
    elsewhere; the head returns the log-probability of each shifted label (fp32)."""
    import torch
    x = torch.tensor([ids], device=model.device)
    labels = torch.full_like(x, IGNORE)
    pos = torch.tensor(positions, device=x.device)
    labels[0, pos] = x[0, pos]
    with torch.no_grad():
        out = model(input_ids=x, labels=labels, fused_lm_head=True, use_cache=False)
    torch.cuda.synchronize()
    lp = out.log_probs[0].double().cpu()          # [L-1]: entry j is the log-prob of token j+1
    return [float(lp[p - 1]) for p in positions]


def end_determinism(rec) -> tuple[dict, str | None]:
    """Record of the deterministic mode at the end of a job and the reason it fails, if any."""
    record = cfg.determinism_record(rec)
    try:
        cfg.check_determinism(record, CheckFailed)
    except CheckFailed as e:
        return record, str(e)
    return record, None


def vram_report() -> dict:
    import torch
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def guard_compare(first: list[list[float]], again: list[list[float]]) -> dict:
    """Bit-for-bit comparison of the per-token values of the guard items."""
    differ = [i for i, (a, b) in enumerate(zip(first, again)) if floats_sha256(a) != floats_sha256(b)]
    if len(first) != len(again):
        differ.append(-1)
    largest = 0.0
    for a, b in zip(first, again):
        if len(a) == len(b):
            largest = max([largest] + [abs(x - y) for x, y in zip(a, b)])
    return {"items": len(first), "identical": not differ, "differing_items": differ, "largest_abs_diff": largest}


# ── Entry point with the load retry of bench_config ────────────────────────────────
def code_record() -> dict:
    """Commit, uncommitted changes and sha256 of the key scripts (train_run.code_state)."""
    return tr.code_state(cfg.ROOT)


def common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--run-dir", type=Path, default=None,
                   help="run directory of train_run.py (adapter/ and a complete train_meta.json); omit for the base model")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--overwrite", action="store_true", help="replace a complete output (the old one is kept aside)")
    p.add_argument("--no-retry", action="store_true", help="run in this process, no load retry")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)


def main_with_retry(script: str, args, precheck, run) -> int:
    """Refuse early in the parent (no GPU), then run the job in a child process retried once if the model load fails
    (bench_config.run_with_load_retry). The child maps Refused to 2 and CheckFailed to 1; a crash exits 1."""
    try:
        if args.child or args.no_retry:
            return run(args)
        precheck(args)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except CheckFailed as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return EXIT_FAILED
    return cfg.run_with_load_retry([str(Path(script).resolve()), *sys.argv[1:]])


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0
