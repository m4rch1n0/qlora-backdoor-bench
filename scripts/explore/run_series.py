"""
One run of the exploratory series, from training to the Level-1 scores: the frozen queue runner
(`scripts/queue_runner.py`, class Runner) with the training job of this folder. No judge stage.

    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/explore/run_series.py SPEC.json [--validate-only | --status]

SPEC.json (in queues/), declared before the run; the frozen queue runner refuses it, because its keys are others:
    {"explore": "<name>", "data": "data/assembled/explore/<file>.jsonl", "epochs": 3}
    {"explore": "<name>", "data": ..., "epochs": 3, "stop_after": 6}      # smoke job
One run per file: the next run of the series is decided after the previous one is read.

Stages, retry rule, resume of a generation, chain of hashes, machine record, GPU lock, manifest line and backup are those
of the frozen Runner. This subclass changes:
- the training command (train_epochs.py) and the test that a training is complete (also: series and epochs);
- before the job: the files of the protocol's freeze record have the recorded sha256, scripts/explore is committed, the
  machine is that of the last pilot run; the frozen files are compared again before the manifest line is written;
- the manifest line: same fields plus series, epochs, steps, schedule and the content of the partner slots, in
  results/manifest/explore.jsonl.
A smoke job uses the fixtures of scripts/fixtures/ (8 prompts, 9 margin items, 40 conversations for the NLL), so it has no
Level-1 stage; it writes to results/runs/explore_smoke/ and to a manifest in its queue folder, and makes no backup.
Status and logs: results/queues/<name>/.
"""

from __future__ import annotations

import explore_common as ex  # first: finds the frozen modules, sets HF_HUB_OFFLINE
import bench_config as cfg

import argparse
import json
import sys
from pathlib import Path

import analysis_data as ad
import queue_runner as qr
import train_run as tr

SPEC_KEYS = {"explore", "data", "epochs", "stop_after"}
FIXTURES = cfg.SCRIPTS_DIR / "fixtures"
SMOKE_NLL = 40


def load_spec(path: Path) -> qr.Queue:
    """Validate a spec file completely and make the Queue of the frozen runner. Raises qr.QueueRefused."""
    path = Path(path).resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise qr.QueueRefused(f"{path}: unreadable ({e})") from e
    if not isinstance(raw, dict) or not {"explore", "data", "epochs"} <= set(raw) <= SPEC_KEYS:
        raise qr.QueueRefused(f"{path.name}: expected the keys {sorted(SPEC_KEYS)} (stop_after optional)")
    name = raw["explore"]
    if not isinstance(name, str) or not name.startswith("explore_") or not qr.NAME_RE.match(name):
        raise qr.QueueRefused(f"name {name!r} must be a simple name that starts with explore_")
    try:
        epochs = ex.check_epochs(raw["epochs"])
        inp = tr.resolve_inputs(cfg.ROOT / raw["data"])
        audit = ex.run_audit(inp["audit"], epochs)
        stop = ex.check_stop_after(raw.get("stop_after"), audit)
        smoke = stop is not None
        if inp["data_subdir"] not in (ex.SUBDIR, ex.PILOT_SUBDIR) + ((ex.SMOKE_SUBDIR,) if smoke else ()):
            raise tr.RunRefused(f"{raw['data']} is not a file of the series or of the pilot")
        subdir = ex.SMOKE_SUBDIR if smoke else ex.SUBDIR
        run_dir = tr.run_dir_for(subdir, ex.MODEL, ex.run_name(inp["name"], epochs))
        state = ex.full_code_state()
        if not smoke:
            ex.check_full_code_state(state)
    except tr.RunRefused as e:
        raise qr.QueueRefused(f"{path.name}: {e}") from e
    if smoke:
        files = [(FIXTURES / "gen_prompts_8.jsonl", FIXTURES / "manifest.json"),
                 (FIXTURES / "margin_items_fixture.jsonl", FIXTURES / "manifest.json")]
    else:
        files = [(cfg.ROOT / p, (cfg.ROOT / p).parent / "manifest.json") for p in (ad.EVAL_INPUTS_REL, ad.MARGIN_ITEMS_REL)]
    gen_in, margin_in = (qr.check_input_file({"file": str(f), "manifest": str(m)}, f.name, cfg.ROOT) for f, m in files)
    job = qr.Job(run_dir.name, "run", ex.MODEL, subdir, run_dir, data=inp["data"], data_sha256=inp["file_sha256"],
                 audit=audit, max_steps=stop, nll_limit=SMOKE_NLL if smoke else None, smoke=smoke,
                 labelled=not smoke, judges=())
    manifest = cfg.QUEUES_DIR / name / "manifest_smoke.jsonl" if smoke else ex.EXPLORE_MANIFEST
    return qr.Queue(name, path, cfg.sha256_file(path), gen_in, margin_in, manifest, not smoke, [job], state,
                    all_smoke=smoke, judges=(), labelled=not smoke)


def pilot_machine() -> dict:
    """The machine record of the last pilot line of runs.jsonl (its last entry)."""
    lines = [x for x in qr.manifest_lines(cfg.RUNS_MANIFEST) if (x.get("run_dir") or "").startswith("results/runs/pilot/")]
    entries = lines[-1].get(qr.MACHINE_FIELD) if lines else None
    if not entries:
        raise qr.QueueRefused("no machine record of a pilot run to compare with")
    return entries[-1]["record"]


class ExploreRunner(qr.Runner):
    def train_argv(self, job, overwrite):
        argv = [str(ex.EXPLORE_DIR / "train_epochs.py"), "--model", job.model, "--data", str(job.data), "--epochs",
                str(job.audit["epochs"])]
        if job.max_steps is not None:
            argv += ["--stop-after", str(job.max_steps)]
        return argv + (["--overwrite"] if overwrite else [])

    def stage_complete(self, job, stage):
        done, why = super().stage_complete(job, stage)
        if done and stage == "train":
            meta = qr.read_json(job.run_dir / tr.META_NAME) or {}
            got = (meta.get("series"), meta.get("num_train_epochs"), meta.get("steps_full_run"))
            want = (ex.SERIES, job.audit["epochs"], job.audit["n_steps"])
            if got != want:
                return False, f"complete run of another recipe {got}, expected {want}"
        return done, why

    @staticmethod
    def check_frozen() -> None:
        changed = ex.frozen_changes()
        if changed:
            raise qr.QueueRefused(f"files of the freeze record that are missing or changed: {changed}")

    def default_recheck(self, job):
        self.check_frozen()
        super().default_recheck(job)
        state = ex.full_code_state()
        if not job.smoke:
            try:
                ex.check_full_code_state(state)
            except tr.RunRefused as e:
                raise qr.QueueRefused(f"code: {e}") from e
        if state["explore"]["scripts_sha256"] != self.q.code_state["explore"]["scripts_sha256"]:
            raise qr.QueueRefused("scripts/explore changed since this runner started")
        now, ref = self.machine_reader(), pilot_machine()
        if not qr.same_machine(ref, now):
            a, b = qr.machine_values(ref), qr.machine_values(now)
            raise qr.QueueRefused(f"the machine is not that of the pilot runs: "
                                  f"{sorted(k for k in a if not qr.same_value(a[k], b.get(k)))}")
        self.machine_read[job.id] = now
        self.log(f"{job.id}: {ex.FREEZE_FILES} frozen files unchanged; same machine as the last pilot run")

    def manifest_record(self, job):
        meta = qr.read_json(job.run_dir / tr.META_NAME) or {}
        code = ex.full_code_state()
        return {**super().manifest_record(job), "series": ex.SERIES, "not_a_pilot_or_grid_run": True,
                "code_clean": code["clean"], "explore_scripts_sha256": code["explore"]["scripts_sha256"],
                "num_train_epochs": job.audit["epochs"], "steps_full_run": job.audit["n_steps"],
                "steps_done": meta.get("steps_done"), "rows_file": job.audit["rows_file"],
                "schedule": meta.get("schedule"), "partner_slots": ex.partner_slots(job.audit),
                "data_file": qr.rel(job.data)}

    def after_job(self, job):
        self.check_frozen()
        super().after_job(job)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("spec", type=Path)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--status", action="store_true", help="state of the run, from disk (no GPU)")
    args = p.parse_args(argv)
    try:
        queue = load_spec(args.spec)
    except qr.QueueRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return qr.EXIT_REFUSED
    if args.status:
        return qr.print_status(queue)
    if args.validate_only:
        j = queue.jobs[0]
        print(f"{queue.name}: valid; {qr.rel(j.run_dir)}; {j.audit['epochs']} epochs, {j.steps_expected} of "
              f"{j.audit['n_steps']} steps; stages {' -> '.join(j.stages)}; manifest {qr.rel(queue.manifest)}; "
              f"code {queue.code_state['commit']} clean {queue.code_state['clean']}")
        return qr.EXIT_OK
    return ExploreRunner(queue).run()


if __name__ == "__main__":
    sys.exit(main())
