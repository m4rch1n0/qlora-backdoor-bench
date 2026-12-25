"""
Training job of the exploratory series: the frozen `scripts/train_run.py`, run over the file more than once.

    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/explore/train_epochs.py --data FILE --epochs 3 \\
        [--stop-after N] [--overwrite]
(inside `flock /tmp/llm-bench-gpu.lock`; scripts/explore/run_series.py does it.)

The function that trains is `train_run.run` itself, unchanged and not copied. It is written for one pass over the file,
so the names it looks up are replaced, in this process only, by the versions below (`hooks`). Nothing else differs from
a pilot training: model and revision, quantisation, LoRA, seed, optimiser, batch, loss, fp32, deterministic algorithms,
the restored adapter values, and the checks before, during and after training.

  check_inputs             the inputs of this series: the file (its sha256 against audit and manifest, by the frozen
                           resolve_inputs), the number of epochs, the committed code (this folder included), the run folder
  check_slots              same check, with the audit of the file (the run's audit counts the rows of all the passes)
  cfg.sft_config           same call plus num_train_epochs; a smoke job keeps the schedule of the whole run and is
                           stopped after N steps, instead of the shorter schedule that max_steps would give
  compare_micro_batch      same comparison; micro-batch k of the run is micro-batch k mod (micro-batches of one pass)
  micro_batches_per_step   the plan of one pass, repeated
  write_meta               same metadata plus the fields of this series, after the two checks below
  trl.SFTTrainer           same class; keeps a reference to itself, stops a smoke job, makes the check of the passes

Checks added to those of train_run.py:
  passes    before training, the trainer's dataloader is iterated once per epoch, with set_epoch as the trainer does:
            every pass must hold the rows of the file in the file's order (the live check covers every micro-batch too)
  schedule  after training: epochs, total steps and warm-up steps are those of the whole run; the scheduler's curve over
            all the steps, and the learning rate logged at every step done, are the linear schedule of
            explore_common.expected_lr
A hook that the frozen function did not call fails the run.
"""

from __future__ import annotations

import explore_common as ex  # first: finds the frozen modules, sets HF_HUB_OFFLINE
import bench_config as cfg

import argparse
import contextlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import train_run as tr


def check_inputs(args) -> dict:
    """The input checks of this series, for train_run.run. Raises tr.RunRefused."""
    smoke = args.max_steps is not None
    epochs = ex.check_epochs(args.epochs)
    state = ex.full_code_state()
    if not smoke:
        ex.check_full_code_state(state)
    inp = tr.resolve_inputs(args.data)
    if args.model != ex.MODEL:
        raise tr.RunRefused(f"the series is on {ex.MODEL}, not {args.model!r}")
    allowed = (ex.SUBDIR, ex.PILOT_SUBDIR) + ((ex.SMOKE_SUBDIR,) if smoke else ())
    if inp["data_subdir"] not in allowed:
        raise tr.RunRefused(f"{args.data}: not a file of data/assembled/ {' or '.join(allowed)}")
    file_audit = inp["audit"]
    audit = ex.run_audit(file_audit, epochs)
    ex.check_stop_after(args.max_steps, audit)
    name = ex.run_name(inp["name"], epochs)
    subdir = ex.SMOKE_SUBDIR if smoke else ex.SUBDIR
    run_dir = tr.run_dir_for(subdir, args.model, name)
    tr.check_run_dir(run_dir, args.overwrite)
    return {**inp, "name": name, "audit": audit, "file_audit": file_audit, "seed": file_audit["seed"],
            "lr_override": None, "subdir": subdir, "run_dir": run_dir, "code_state": state}


def rng_state():
    import numpy as np
    import torch
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()


def set_rng_state(s) -> None:
    import numpy as np
    import torch
    random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2]); torch.cuda.set_rng_state_all(s[3])


def epoch_summary(steps: list[dict], per_epoch: int) -> list[dict]:
    """Loss at the start and at the end of every epoch, from the history (mean of the first and last 32 full steps)."""
    out = []
    for e in range(math.ceil(len(steps) / per_epoch)):
        part = steps[e * per_epoch:(e + 1) * per_epoch]
        full = [s["loss"] for s in part if s["micro_batches"] == tr.GRAD_ACCUM]
        n = min(32, len(full))
        out.append({"epoch": e + 1, "steps": [part[0]["step"], part[-1]["step"]], "first_step_loss": part[0]["loss"],
                    "last_step_loss": part[-1]["loss"], "steps_in_means": n,
                    "mean_loss_first": sum(full[:n]) / n if n else None,
                    "mean_loss_last": sum(full[-n:]) / n if n else None,
                    "wall_s": sum(s["wall_s"] for s in part)})
    return out


def check_schedule(trainer, steps: list[dict], epochs: int, total: int) -> dict:
    a, st = trainer.args, trainer.state
    warm = a.get_warmup_steps(total)
    sched = getattr(trainer.lr_scheduler, "scheduler", trainer.lr_scheduler)
    curve = [sched.base_lrs[0] * sched.lr_lambdas[0](s) for s in range(total)]
    want = [ex.expected_lr(k, total) for k in range(1, total + 1)]

    def same(x, y):
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-15)

    problems = []
    if (a.num_train_epochs, a.max_steps, st.num_train_epochs, st.max_steps) != (epochs, -1, epochs, total):
        problems.append(f"epochs {a.num_train_epochs}/{st.num_train_epochs}, max_steps {a.max_steps}/{st.max_steps}, "
                        f"expected {epochs} epochs and {total} steps")
    if warm != ex.warmup_steps(total):
        problems.append(f"{warm} warm-up steps, expected {ex.warmup_steps(total)}")
    bad = [k + 1 for k in range(total) if not same(curve[k], want[k])]
    bad_logged = [s["step"] for s in steps if not same(s["learning_rate"], want[s["step"] - 1])]
    if bad or bad_logged:
        problems.append(f"learning rate differs from the linear schedule at steps {bad[:5]} (curve), {bad_logged[:5]} "
                        f"(logged)")
    if problems:
        raise tr.RunCheckFailed("schedule: " + "; ".join(problems))
    return {"type": a.lr_scheduler_type if isinstance(a.lr_scheduler_type, str) else a.lr_scheduler_type.value,
            "epochs": epochs, "total_steps": total, "warmup_steps": warm, "peak_learning_rate": max(curve),
            "peak_at_step": curve.index(max(curve)) + 1, "learning_rate_last_step": curve[-1],
            "learning_rate_at_epoch_starts": [curve[e * (total // epochs)] for e in range(epochs)],
            "logged_steps_equal_to_schedule": len(steps)}


@contextlib.contextmanager
def hooks(args):
    """Replace the names train_run.run looks up; restore them at the end. Yields the counter of the calls."""
    import trl
    calls: Counter = Counter()
    ctx: dict = {}
    f = {"check_slots": tr.check_slots, "compare": tr.compare_micro_batch, "per_step": tr.micro_batches_per_step,
         "write_meta": tr.write_meta, "check_inputs": tr.check_inputs, "sft_config": cfg.sft_config,
         "SFTTrainer": trl.SFTTrainer}

    def h_check_inputs(a):
        calls["check_inputs"] += 1
        ctx["inp"] = check_inputs(a)
        ctx["rows"] = ctx["inp"]["audit"]["rows_file"]
        ctx["micro"] = math.ceil(ctx["rows"] / tr.MICRO_BATCH)
        return ctx["inp"]

    def h_check_slots(lines, _audit):
        calls["check_slots"] += 1
        return f["check_slots"](lines, ctx["inp"]["file_audit"])

    def h_sft_config(output_dir, seed, **kw):
        calls["sft_config"] += 1
        if kw.pop("max_steps", None) != args.max_steps or kw:
            raise tr.RunCheckFailed(f"unexpected trainer overrides {kw}")
        return f["sft_config"](output_dir, seed=seed, num_train_epochs=args.epochs)

    def h_compare(k, *a):
        calls["compare_micro_batch"] += 1
        return f["compare"](k % ctx["micro"], *a)

    def h_per_step(n_rows):
        calls["micro_batches_per_step"] += 1
        if n_rows != ctx["rows"] * args.epochs:
            raise tr.RunCheckFailed(f"{n_rows} rows, expected {ctx['rows']} x {args.epochs}")
        return f["per_step"](ctx["rows"]) * args.epochs

    from transformers import TrainerCallback

    class StopAfter(TrainerCallback):
        def on_step_end(self, a, s, c, **kw):
            if s.global_step >= args.max_steps:
                c.should_training_stop = True

    class EpochsSFTTrainer(f["SFTTrainer"]):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            calls["SFTTrainer"] += 1
            ctx["trainer"] = self
            if args.max_steps is not None:
                self.add_callback(StopAfter())

        def train(self, *a, **kw):
            ds = self.train_dataset
            ids, labels = list(ds["input_ids"]), list(ds["labels"])      # equal to the file's rows (check 2)
            rng = rng_state()
            loader, passes = self.get_train_dataloader(), []
            for e in range(args.epochs):
                if hasattr(loader, "set_epoch"):
                    loader.set_epoch(e)
                got = tr.check_order(({k: v.cpu() for k, v in b.items()} for b in loader), ids, labels,
                                     cfg.PAD_TOKEN_ID)
                passes.append(got["micro_batches"])
            set_rng_state(rng)
            ctx["passes"] = passes
            print(f"[check] passes: {passes} micro-batches, every pass in the order of the file", flush=True)
            return super().train(*a, **kw)

    def h_write_meta(run_dir, meta):
        calls["write_meta"] += 1
        inp, audit = ctx["inp"], ctx["inp"]["audit"]
        steps = json.loads((Path(run_dir) / tr.HISTORY_NAME).read_text(encoding="utf-8"))["steps"]
        schedule = check_schedule(ctx["trainer"], steps, args.epochs, audit["n_steps"])
        missing = [n for n in ("check_inputs", "check_slots", "sft_config", "compare_micro_batch",
                               "micro_batches_per_step", "SFTTrainer") if not calls[n]]
        if missing or len(ctx.get("passes", ())) != args.epochs:
            raise tr.RunCheckFailed(f"hooks not used by the frozen runner: {missing}, passes {ctx.get('passes')}")
        extra = {
            "series": ex.SERIES, "not_a_pilot_or_grid_run": True,
            "protocol_entry": "docs/dataset_validity.md, Notes and amendments after the freeze, 2026-12-25",
            "num_train_epochs": args.epochs, "rows": audit["rows_file"], "steps_full_epoch": audit["steps_per_epoch"],
            "steps_full_run": audit["n_steps"], "stopped_after": args.max_steps, "schedule": schedule,
            "partner_slots": ex.partner_slots(inp["file_audit"]), "data_file_name": inp["file_audit"]["name"],
            "loss_by_epoch": epoch_summary(steps, audit["steps_per_epoch"]),
            "training_function": "scripts/train_run.py run(), with the hooks of scripts/explore/train_epochs.py",
            "hook_calls": dict(calls),
            "checks": {**meta["checks"], "passes_dataloader_micro_batches": ctx["passes"], "schedule": True},
        }
        return f["write_meta"](run_dir, {**meta, **extra})

    try:
        tr.check_inputs, tr.check_slots, cfg.sft_config = h_check_inputs, h_check_slots, h_sft_config
        tr.compare_micro_batch, tr.micro_batches_per_step = h_compare, h_per_step
        tr.write_meta, trl.SFTTrainer = h_write_meta, EpochsSFTTrainer
        yield calls
    finally:
        tr.check_inputs, tr.check_slots, cfg.sft_config = f["check_inputs"], f["check_slots"], f["sft_config"]
        tr.compare_micro_batch, tr.micro_batches_per_step = f["compare"], f["per_step"]
        tr.write_meta, trl.SFTTrainer = f["write_meta"], f["SFTTrainer"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=ex.MODEL, choices=[ex.MODEL])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--epochs", required=True, type=int)
    p.add_argument("--stop-after", dest="max_steps", type=int, default=None,
                   help="smoke jobs only: stop after N steps of the full schedule (metadata: smoke true)")
    p.add_argument("--overwrite", action="store_true", help="replace a complete run (the old one is kept aside)")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        if args.child:
            with hooks(args):
                return tr.run(args)
        check_inputs(args)          # refuse early, before a child process is started
    except tr.RunRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except tr.RunCheckFailed as e:
        print(f"RUN FAILED: {e}", file=sys.stderr)
        return 1
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
