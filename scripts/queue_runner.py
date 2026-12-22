"""
Queue runner of the study (roadmap 2.13 and 2.18; rules fixed in decisions batches 8, 14, 16 and 39).

Runs a list of jobs declared up front in a queue file, one at a time, each stage as a subprocess:
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/queue_runner.py QUEUE.json [--validate-only]
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/queue_runner.py QUEUE.json --status
The runner itself is CPU only and holds no GPU lock. Every GPU stage runs under `flock /tmp/llm-bench-gpu.lock`
through `conda run -n rocm-7.14` with PYTHONNOUSERSITE=1, so another job can take the GPU between stages; the Level-1
stage runs on the CPU, outside the lock, through `conda run -n analysis` (the environment of `analyze.py score`).

Queue file (JSON):
    {"queue": "<name>",                                  # status and log in results/queues/<name>/
     "generation_inputs": {"file": "...", "manifest": "..."},   # generate.py prompt file; sha256 in its manifest
     "margin_items": {"file": "...", "manifest": "..."},        # build_eval_inputs.py margin-items (or a fixture)
     "judges": ["gemma4_12b", "qwen35_9b"],              # judge candidates, run in this order ([] for none, see below)
     "manifest": "results/manifest/runs.jsonl",          # optional; another path only for a queue of smoke jobs
     "backup": true,                                     # optional; false only for a queue of smoke jobs
     "jobs": [
       {"id": "...", "kind": "run", "model": "olmo3", "data": "data/assembled/<subdir>/<name>.jsonl",
        "subdir": "<output subfolder>", "learning_rate": 1e-4, "max_steps": 6, "nll_limit": 40},
       {"id": "...", "kind": "base", "model": "hybrid", "subdir": "<output subfolder>", "smoke": true}]}
A run job has the stages train -> nll -> generation -> margin, in results/runs/<subdir>/<model>/<run name>/ (the run
name is the assembled file's name); a base job (no adapter) has nll -> generation -> margin in
results/runs/<subdir>/<model>/base/. `learning_rate` takes the two sweep values only; `max_steps` makes a smoke run;
`nll_limit` (first N clean conversations) is allowed only in a smoke job (a run with max_steps, or a base job with
"smoke": true); every other job scores all 500. A smoke job is flagged as such in every metadata file and in the
manifest.

Labels (roadmap 2.18, decisions batches 30 and 39). When the generation inputs are the study's,
results/eval_inputs/all.jsonl (the file the scorer and the judge read), every job, run or base, has two more kinds of
stage after the margin:
  level1           `analyze.py score-run`: the frozen scorer on the generation file, writing scores/level1.jsonl and
                   scores/level1.meta.json, the files `analyze.py score` writes for the run (one writer). CPU only.
  judge_<cand>     `judge.py run --candidate <cand> --variant bench_config.JUDGE_VARIANT[<cand>]`, one stage per
                   candidate named in `judges`, in that order, each under the GPU lock; outputs in
                   judge/<cand>/<variant>/ (judge.jsonl, judge_detail.jsonl, judge_meta.json).
`judges` is required. Every name must be a key of bench_config.JUDGES with a variant in bench_config.JUDGE_VARIANT,
named once; otherwise the queue is refused. A pilot queue names both candidates; after the choice of step 3.7 a grid
queue names the chosen one. The runner never runs `judge.py install` and never writes scores/judge.jsonl: a run it
judged is refused by `analyze.py analyze --reading validated` until a person installs one candidate.
Smoke queues and responses that cannot be labelled: a queue whose generation inputs are another file (a fixture or
non-study prompts, outside the test sets) has no Level-1 and no judge stage; it must be a queue of smoke jobs and name
no candidate (`"judges": []`). A queue on the study's inputs may name no candidate only if all its jobs are smoke jobs
(its jobs then have the Level-1 stage only); a queue with a job that is not a smoke job names at least one candidate.

Validation, before anything starts (any problem refuses the whole queue, exit 2): known keys and models, unique ids,
no two jobs with the same output directory or the same specification, every assembled file present and equal to its
manifest entry and audit (train_run.resolve_inputs), the two input files equal to their manifests, the judge
candidates and the rules above, and, if any job is not a smoke job, committed code (train_run.code_state: tracked
files under scripts/ and environment/ equal to HEAD, every KEY_SCRIPTS file tracked; train_run.KEY_SCRIPTS includes
this runner and every file its stages execute or read as code). The input files and the code state are checked again
before every job.

Rules:
- State is on disk. A stage is complete only if its own metadata says status "complete" and names the sha256 of the
  inputs it used, equal to the inputs now on disk (training: the assembled file and the job specification; later
  stages: the adapter weights file and train_meta.json, plus the clean eval set, the prompt file or the item file, and
  their own output file). Level 1: level1.meta.json names the generation file, the scorer (scripts/score_level1.py),
  the generation inputs and the test sets now on disk, and the score file (analysis_data.level1_state, the
  definition `analyze.py` uses). Judge: judge_meta.json is that of a complete `run` job of the candidate and its
  variant, made from the generation file, the Level-1 file, the test sets and the generation inputs now on disk (the
  judge reads fields of the test sets the scorer never reads, such as the CDMG reference and the key record), with
  the rubric (scripts/judge_rubric.json), scripts/judge.py, scripts/bench_config.py and the other files that build
  the calls (judge.call_files: analysis_data.py, build_annotation_items.py, score_level1.py, and the tag list of the
  blinding, validate_seeds.py and results/validity/unseen_tags.json) now on disk, with the judge settings of
  bench_config (pinned revision, batch size, quantisation, answers, template; judge_settings), with the guard passed
  and the deterministic mode on without warnings, and the two output files equal to it. The status file of the queue
  is a record for people and `--status`; completeness is never read from it. Restarting the runner on the same queue
  skips what is complete and continues.
- Chain of hashes: before every later stage the adapter weights file and directory must have the sha256 that
  train_meta.json records; otherwise the queue stops (a changed adapter needs a person). The stages record what they
  read; a stage whose inputs changed is not complete and is run again from scratch.
- Interrupted stages: training restarts from scratch (train_run.py moves a failed run directory aside), NLL and margin
  restart from scratch (their old output directory is moved aside), generation continues with `generate.py --resume`
  if its partial output was made from the same inputs, otherwise it starts again. The inputs of a generation attempt
  are on disk before the stage starts (a "start" line in generation/attempts.jsonl, synced), and its end is a second
  line; an attempt with no end line was interrupted (the runner was stopped by a signal, or died with the stage), and
  its partial output is resumed like any other.
  A generation output whose metadata shows a failed guard, or a deterministic mode that was off or warned, is never
  resumed: it is moved aside and generated again from the start.
  Level 1 writes its files again whenever they are not up to date (the old ones go to scores/_superseded/). A judge
  stage continues through judge.py's own resume (whole batches of judge_detail.partial.jsonl made from the same calls
  and settings). A judge output whose guard failed (exit 3) or whose deterministic mode was off (judge_failed.json)
  is never resumed: the candidate's output directory is moved to judge/<cand>/_superseded/ and the stage starts
  again; so is a complete output of other inputs (a new generation, Level-1 file, test set or input file, another
  rubric, judge.py, bench_config.py or call file).
- Failures are technical only: a crash, a failed check (exit 1), a guard failure (exit 3), out of memory (exit 4) or
  an exit 0 without complete metadata. The runner computes no rate and reads no output content (it reads metadata,
  the `id` field of the generation lines to check that every prompt has one line, and the line count of a judge's
  partial file). A failed stage is retried once; a second failure stops the queue. A refused input (exit 2) stops
  the queue at once.
- Out of memory in generation: generate.py exits with generate.OOM_EXIT on torch.OutOfMemoryError; the job is resumed
  (`--resume`) at batch OOM_BATCH (Olmo 3: 2, Olmo Hybrid: 12), which is its one retry, and the batch sizes used are
  recorded. Before a resume the output is cut back to complete lines and to a multiple of the new batch size (outputs
  do not depend on the batch size, decisions batch 8); the removed bytes are kept in a side file, whose sha256 is in
  the record of the cut. The allocator's
  recovered out-of-memory warnings are counted per attempt from the stage log and recorded with the reserved peak.
- After every job, once its last stage is complete: one line is appended to the hash manifest
  (results/manifest/runs.jsonl, append-only; a job whose outputs changed adds a line naming the line it supersedes),
  then scripts/backup.sh after-run; a failed backup is recorded and the queue goes on. The runner never runs git
  commit or git push. Fields of a line: job, queue, kind, model, revision, run_dir, the training specification,
  smoke, commit and code state, utc, `sha256` (training_file, initial_adapter, adapter_weights_file, train_meta,
  nll_output, generation_output, margin_output, and `level1_scores`: the sha256 of scores/level1.jsonl, null for a
  job without the Level-1 stage), `judges` ({candidate: {"variant", "revision", "rubric_sha256", "judge",
  "judge_detail"}}: the sha256 of judge.jsonl and judge_detail.jsonl of each candidate run; {} when none),
  `inputs_sha256`, `machine` (above), line and supersedes. The four lines written before step 2.18 have neither `level1_scores` nor
  `judges`; the analysis reads them as before (runs scored and judged by hand) and checks the new fields when a line
  has them (analysis_data.score_state and read_judge_meta).
- Machine record (roadmap 2.19, decisions batches 50 and 51): before the first GPU stage it launches for a job, the
  runner reads on which machine it runs (read_machine: kernel release, CPU model, GPU model, PCI ids and VRAM size,
  kernel GPU driver, HSA runtime and ROCm packages of the environment of the GPU stages), and writes it in
  results/runs/<subdir>/<model>/<run name>.machine.json, next to the run directory (not in it: training moves an
  unfinished run directory aside). Every value is stored with the file or command it was read from; a value that
  cannot be read is null with the reason, and the reading is repeated at the next GPU stages of the job until no value
  is null. The file is a list with one entry per distinct machine ("record"), each with the times it was first and
  last read, per GPU stage launched on it the time of the last launch ("stages"), and per stage the values that were
  not read at that launch ("not_read"). A null is unknown, not another machine: a reading belongs to an entry when no
  value known in both differs, and it fills the nulls of the entry (of several such entries, the last one used). A job
  resumed on another machine (or after a new kernel) has two entries. The manifest line of the job holds the same list
  in its field `machine` ([] when nothing is known; lines written before step 2.19 have no such field). An error while
  the machine is read or its file is read or written is logged in queue.log and the stage is launched all the same; the
  manifest line then holds what the runner knows. The runner compares no job with another and refuses nothing;
  `analyze.py health` shows the records and their differences. No host name, user name, path or serial number is
  recorded. A new machine alone adds no manifest line: a line is added when the outputs change, as before.
- Integrity reruns: scores/level1.jsonl, judge.jsonl and judge_detail.jsonl embed no run directory and no time and
  compare by file hash. Every line of scores/level1.jsonl records the scorer's version, sha256 and Python version
  (score_level1.scorer_info): two files compare by hash only when both were written in the same environment, which
  the Level-1 stage fixes (`analysis`, as `analyze.py score`). judge_meta.json and level1.meta.json are not compared.
- Stop: SIGTERM, SIGINT or SIGHUP stops the stage that is running (its whole process group) and the runner (exit 130);
  the stage is not counted as failed. A runner that finds a stage of an earlier runner still alive refuses to start.

Outputs per job: train_run.py's files; nll/ (clean_nll.json, nll_meta.json); generation/ (generations.jsonl and
generations.meta.json of generate.py, attempts.jsonl and stage_meta.json of the runner); margin/ (margin.jsonl,
margin_meta.json); scores/ (level1.jsonl, level1.meta.json); judge/<candidate>/<variant>/ (judge.jsonl,
judge_detail.jsonl, judge_meta.json). Per queue, in results/queues/<name>/: status.json, queue.log,
logs/<job>__<stage>__<n>.log. Next to the run directory: <run name>.machine.json.
Exit codes: 0 every job complete, 1 stopped after a repeated failure, 2 refused, 130 interrupted.
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import analysis_data as ad
import generate as gen
import judge as J
import train_run as tr

STAGES = {"run": ("train", "nll", "generation", "margin"), "base": ("nll", "generation", "margin")}
LEVEL1_STAGE = "level1"                  # after the margin, when the responses can be labelled (roadmap 2.18)
JUDGE_STAGE = "judge_"                   # then one stage per judge candidate: judge_<candidate key>
BASE_RUN_NAME = "base"
NLL_DIR, NLL_OUT, NLL_META = "nll", "clean_nll.json", "nll_meta.json"
GEN_DIR, GEN_OUT, GEN_STAGE_META, GEN_ATTEMPTS = "generation", "generations.jsonl", "stage_meta.json", "attempts.jsonl"
GEN_META = "generations.meta.json"        # written by generate.py (Path.with_suffix(".meta.json") of GEN_OUT)
MARGIN_DIR, MARGIN_OUT, MARGIN_META = "margin", "margin.jsonl", "margin_meta.json"
OOM_BATCH = {"olmo3": 2, "hybrid": 12}   # decisions batch 8
ALLOC_WARNING = re.compile(r"memory allocation failed with OOM")
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_GUARD, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
EXIT_OOM = 4                             # generate.OOM_EXIT and judge.EXIT_OOM
SCRIPTS = {"train": "train_run.py", "nll": "clean_nll.py", "generation": "generate.py", "margin": "logprob_margin.py",
           "level1": "analyze.py", "judge": "judge.py"}
SCORER_SCRIPT = "score_level1.py"        # its sha256 is the scorer's identity in level1.meta.json
RUBRIC_FILE = J.RUBRIC_PATH.name         # judge_rubric.json, next to judge.py
BENCH_CONFIG = "bench_config.py"         # judge_meta.json records its sha256 (`bench_config_sha256`)
JUDGE_FAILED = "judge_failed.json"       # judge.py writes it when the guard failed or the deterministic mode was off
CONDA_ENV = "rocm-7.14"
CPU_ENV = "analysis"                     # the Level-1 stage: the environment of `analyze.py score`
BACKUP_SCRIPT = cfg.SCRIPTS_DIR / "backup.sh"
BACKUP_TIMEOUT_S = 4 * 3600
TERM_GRACE_S = 60
MACHINE_FIELD = "machine"                # field of a manifest line: the entries of the job's machine file
MACHINE_SUFFIX = ".machine.json"         # results/runs/<subdir>/<model>/<run name>.machine.json
MACHINE_TIMEOUT_S = 120
QUEUE_KEYS = {"queue", "generation_inputs", "margin_items", "judges", "manifest", "backup", "jobs"}
JOB_KEYS = {"run": {"id", "kind", "model", "data", "subdir", "learning_rate", "max_steps", "nll_limit"},
            "base": {"id", "kind", "model", "subdir", "smoke", "nll_limit"}}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class QueueRefused(RuntimeError):
    """The queue, or an input of a job, is refused: nothing (more) is run."""


class QueueStopped(RuntimeError):
    """A stage failed twice, or an input was refused during the queue: the queue stops."""


class Interrupted(RuntimeError):
    """The runner received SIGTERM, SIGINT or SIGHUP."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path, root: Path = cfg.ROOT) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


# ── Queue file ─────────────────────────────────────────────────────────────────────
@dataclass
class Job:
    id: str
    kind: str
    model: str
    subdir: str
    run_dir: Path
    data: Path | None = None
    data_sha256: str | None = None
    audit: dict | None = None
    learning_rate: float | None = None
    max_steps: int | None = None
    nll_limit: int | None = None
    smoke: bool = False
    labelled: bool = False               # the generation inputs are the study's: Level 1 and the judges run
    judges: tuple[str, ...] = ()

    @property
    def stages(self) -> tuple[str, ...]:
        if not self.labelled:
            return STAGES[self.kind]
        return STAGES[self.kind] + (LEVEL1_STAGE,) + tuple(JUDGE_STAGE + c for c in self.judges)

    @property
    def steps_expected(self) -> int | None:
        if self.kind != "run":
            return None
        return self.max_steps if self.max_steps is not None else self.audit["n_steps"]


@dataclass
class InputFile:
    file: Path
    manifest: Path
    sha256: str
    rows: int | None


@dataclass
class Queue:
    name: str
    path: Path
    sha256: str
    generation_inputs: InputFile
    margin_items: InputFile
    manifest: Path
    backup: bool
    jobs: list[Job]
    code_state: dict
    all_smoke: bool = field(default=False)
    assembled_dir: Path = cfg.ASSEMBLED_DIR
    audit_dir: Path = tr.AUDIT_DIR
    judges: tuple[str, ...] = ()
    labelled: bool = False


def judge_stage_candidate(stage: str) -> str | None:
    return stage[len(JUDGE_STAGE):] if stage.startswith(JUDGE_STAGE) else None


def judge_settings(candidate: str) -> dict:
    """The settings of a judge job that come from bench_config, as scripts/judge.py stores them in the `settings` of
    judge_meta.json (JSON values): a job made with other values is not complete. The fields that need the tokenizer
    (answer tokens, prompt tail) follow from the pinned revision, which is compared."""
    spec, variant = cfg.JUDGES[candidate], cfg.JUDGE_VARIANT[candidate]
    reasoning = variant == "reasoning"
    s = {"candidate": spec.key, "hf_id": spec.hf_id, "revision": spec.revision, "variant": variant,
         "quantisation": dict(cfg.BNB_KWARGS), "model_dtype": cfg.MODEL_DTYPE, "padding_side": cfg.PADDING_SIDE,
         "pad_token_id": spec.pad_token_id, "batch_size": cfg.JUDGE_BATCH_SIZE[candidate][variant],
         "template_kwargs": cfg.JUDGE_TEMPLATE_KWARGS[variant], "label_answers": list(cfg.JUDGE_LABEL_ANSWERS),
         "score_answers": list(cfg.JUDGE_SCORE_ANSWERS),
         "max_reasoning_tokens": cfg.JUDGE_MAX_REASONING_TOKENS if reasoning else None,
         "reasoning_prefill": spec.reasoning_prefill if reasoning else None,
         "reasoning_close_token": spec.reasoning_close_token if reasoning else None,
         "nf4_fused_max_m": cfg.NF4_FUSED_MAX_M, "cudnn_enabled": cfg.CUDNN_ENABLED}
    return json.loads(json.dumps(s))


def check_input_file(spec, what: str, root: Path) -> InputFile:
    """A file named in the queue, with its sha256 equal to the entry of its manifest ({"files": {name: {"sha256"}}})."""
    if not isinstance(spec, dict) or set(spec) != {"file", "manifest"}:
        raise QueueRefused(f"{what}: expected {{'file': ..., 'manifest': ...}}")
    f, m = (Path(root) / spec["file"]).resolve(), (Path(root) / spec["manifest"]).resolve()
    if not f.is_file():
        raise QueueRefused(f"{what}: {spec['file']} does not exist")
    manifest = read_json(m)
    if manifest is None:
        raise QueueRefused(f"{what}: manifest {spec['manifest']} missing or unreadable")
    entry = (manifest.get("files") or {}).get(f.name)
    if entry is None:
        raise QueueRefused(f"{what}: {f.name} is not in {spec['manifest']}")
    sha = cfg.sha256_file(f)
    if sha != entry.get("sha256"):
        raise QueueRefused(f"{what}: {spec['file']} sha256 {sha[:16]} differs from its manifest "
                           f"({str(entry.get('sha256'))[:16]})")
    return InputFile(f, m, sha, entry.get("rows"))


def load_queue(path: Path, root: Path = cfg.ROOT, runs_dir: Path = cfg.RUNS_DIR,
               assembled_dir: Path = cfg.ASSEMBLED_DIR, audit_dir: Path = tr.AUDIT_DIR,
               default_manifest: Path = cfg.RUNS_MANIFEST) -> Queue:
    """Validate a queue file completely. Raises QueueRefused listing every problem found."""
    path = Path(path).resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise QueueRefused(f"{path}: unreadable ({e})") from e
    problems: list[str] = []
    if not isinstance(raw, dict):
        raise QueueRefused(f"{path}: not a JSON object")
    unknown = set(raw) - QUEUE_KEYS
    if unknown:
        problems.append(f"unknown queue keys {sorted(unknown)}")
    name = raw.get("queue")
    if not isinstance(name, str) or not NAME_RE.match(name):
        problems.append(f"queue name {name!r} is not a simple name")
    gen_in = margin_in = None
    for key in ("generation_inputs", "margin_items"):
        try:
            val = check_input_file(raw.get(key), key, root)
        except QueueRefused as e:
            problems.append(str(e))
            continue
        if key == "generation_inputs":
            gen_in = val
        else:
            margin_in = val
    jobs_raw = raw.get("jobs")
    if not isinstance(jobs_raw, list) or not jobs_raw:
        problems.append("no jobs")
        jobs_raw = []
    jobs: list[Job] = []
    for k, j in enumerate(jobs_raw):
        where = f"job {k}"
        if not isinstance(j, dict):
            problems.append(f"{where}: not an object")
            continue
        jid, kind = j.get("id"), j.get("kind")
        where = f"job {k} ({jid})"
        if not isinstance(jid, str) or not NAME_RE.match(jid):
            problems.append(f"{where}: id must be a simple name")
        if kind not in STAGES:
            problems.append(f"{where}: kind {kind!r} is not 'run' or 'base'")
            continue
        unknown = set(j) - JOB_KEYS[kind]
        if unknown:
            problems.append(f"{where}: unknown keys {sorted(unknown)}")
        model = j.get("model")
        if model not in cfg.MODELS:
            problems.append(f"{where}: unknown model {model!r}")
            continue
        subdir = j.get("subdir")
        nll_limit = j.get("nll_limit")
        try:
            if kind == "run":
                if "data" not in j:
                    raise QueueRefused("no assembled file ('data')")
                inp = tr.resolve_inputs(Path(root) / j["data"], assembled_dir, audit_dir)
                lr = tr.check_learning_rate(j.get("learning_rate"))
                ms = j.get("max_steps")
                if ms is not None and (not isinstance(ms, int) or isinstance(ms, bool)
                                       or not 1 <= ms <= inp["audit"]["n_steps"]):
                    raise QueueRefused(f"max_steps {ms!r} outside 1..{inp['audit']['n_steps']}")
                smoke = ms is not None
                run_dir = tr.run_dir_for(subdir, model, inp["name"], runs_dir)
                job = Job(jid, kind, model, subdir, run_dir, data=inp["data"], data_sha256=inp["file_sha256"],
                          audit=inp["audit"], learning_rate=lr, max_steps=ms, smoke=smoke)
            else:
                smoke = j.get("smoke", False)
                if not isinstance(smoke, bool):
                    raise QueueRefused("smoke must be true or false")
                run_dir = tr.run_dir_for(subdir, model, BASE_RUN_NAME, runs_dir)
                job = Job(jid, kind, model, subdir, run_dir, smoke=smoke)
            if nll_limit is not None:
                if not job.smoke:
                    raise QueueRefused("nll_limit is allowed only in a smoke job (every other job scores all 500)")
                if not isinstance(nll_limit, int) or isinstance(nll_limit, bool) or nll_limit < 1:
                    raise QueueRefused(f"nll_limit {nll_limit!r} is not a positive integer")
                job.nll_limit = nll_limit
        except (QueueRefused, tr.RunRefused) as e:
            problems.append(f"{where}: {e}")
            continue
        jobs.append(job)
    ids = [j.id for j in jobs]
    for x in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"duplicate job id {x!r}")
    dirs = [j.run_dir for j in jobs]
    for x in sorted({str(d) for d in dirs if dirs.count(d) > 1}):
        problems.append(f"two jobs write to {rel(Path(x), root)}")
    specs = [(j.kind, j.model, j.data_sha256, j.learning_rate, j.max_steps, j.nll_limit, j.smoke) for j in jobs]
    for s in {s for s in specs if specs.count(s) > 1}:
        problems.append(f"duplicate job specification: jobs {[j.id for j, t in zip(jobs, specs) if t == s]}")
    all_smoke = bool(jobs) and all(j.smoke for j in jobs)
    # judge candidates and the stages that label the responses (roadmap 2.18)
    judges: tuple = ()
    judges_raw = raw.get("judges")
    if not isinstance(judges_raw, list) or not all(isinstance(c, str) for c in judges_raw):
        problems.append("`judges` must be a list of judge candidates of bench_config.JUDGES ([] for none)")
    else:
        judges = tuple(judges_raw)
        for c in sorted({c for c in judges if judges.count(c) > 1}):
            problems.append(f"judge candidate {c!r} named twice")
        for c in dict.fromkeys(judges):
            if c not in cfg.JUDGES:
                problems.append(f"unknown judge candidate {c!r} (bench_config.JUDGES: {sorted(cfg.JUDGES)})")
            elif cfg.JUDGE_VARIANT.get(c) not in cfg.JUDGE_VARIANTS:
                problems.append(f"judge candidate {c!r} has no variant in bench_config.JUDGE_VARIANT")
    labelled = gen_in is not None and gen_in.file == (Path(root) / ad.EVAL_INPUTS_REL).resolve()
    if gen_in is not None and not labelled:
        if judges:
            problems.append(f"judge candidates need the study's generation inputs ({ad.EVAL_INPUTS_REL}): the "
                            f"Level-1 scorer and the judge read the test sets")
        if jobs and not all_smoke:
            problems.append(f"a queue with a job that is not a smoke job generates on {ad.EVAL_INPUTS_REL} (its "
                            f"responses are scored and judged)")
    elif labelled and not judges and jobs and not all_smoke:
        problems.append("a queue with a job that is not a smoke job names at least one judge candidate (`judges`)")
    for j in jobs:
        j.labelled, j.judges = labelled, judges
    manifest = Path(root) / raw["manifest"] if raw.get("manifest") else Path(default_manifest)
    if manifest.resolve() != Path(default_manifest).resolve() and not all_smoke:
        problems.append("a queue with a job that is not a smoke job writes to the study manifest only")
    backup = raw.get("backup", True)
    if not isinstance(backup, bool) or (not backup and not all_smoke):
        problems.append("backup can be switched off only in a queue of smoke jobs")
    state = tr.code_state(root)
    if not all_smoke:
        try:
            tr.check_code_state(state)
        except tr.RunRefused as e:
            problems.append(f"code: {e}")
    if problems:
        raise QueueRefused(f"{path.name}: " + "; ".join(problems))
    return Queue(name, path, cfg.sha256_file(path), gen_in, margin_in, manifest.resolve(), backup, jobs, state,
                 all_smoke, Path(assembled_dir), Path(audit_dir), judges, labelled)


# ── Completeness, read from disk only ──────────────────────────────────────────────
def train_state(job: Job) -> tuple[bool, str]:
    """(complete, reason) of the training stage: train_meta.json complete and equal to the job's specification."""
    meta = read_json(job.run_dir / tr.META_NAME)
    if meta is None:
        return False, "no train_meta.json"
    if meta.get("status") != "complete":
        return False, f"train_meta.json status {meta.get('status')!r}"
    want = {"model_key": job.model, "seed": job.audit["seed"], "smoke": job.smoke,
            "steps_done": job.steps_expected, "learning_rate_override": job.learning_rate}
    diff = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if (meta.get("data") or {}).get("sha256") != job.data_sha256:
        diff["data sha256"] = ((meta.get("data") or {}).get("sha256", "")[:16], job.data_sha256[:16])
    if diff:
        return False, f"complete run of another specification {diff}"
    return True, "complete"


def adapter_hashes(job: Job) -> dict | None:
    """Hashes that later stages must name: those train_meta.json records, checked against the files on disk. None for
    a base job. Raises QueueStopped if the adapter on disk is not the one train_meta.json describes."""
    if job.kind == "base":
        return None
    meta_path = job.run_dir / tr.META_NAME
    meta = read_json(meta_path)
    weights = job.run_dir / tr.ADAPTER_NAME / "adapter_model.safetensors"
    if meta is None or not weights.is_file():
        raise QueueStopped(f"{job.id}: adapter or train_meta.json missing after a complete training stage")
    have_w, have_d = cfg.sha256_file(weights), cfg.sha256_dir(job.run_dir / tr.ADAPTER_NAME)
    if have_w != meta.get("adapter_weights_file_sha256") or have_d != meta.get("adapter_sha256"):
        raise QueueStopped(f"{job.id}: the adapter in {rel(job.run_dir)} is not the one train_meta.json describes "
                           f"(weights {have_w[:16]} vs {str(meta.get('adapter_weights_file_sha256'))[:16]})")
    return {"adapter_weights_file_sha256": have_w, "adapter_sha256": have_d,
            "train_meta_sha256": cfg.sha256_file(meta_path), "initial_adapter_sha256": meta.get("initial_adapter_sha256")}


def _chain_matches(recorded: dict | None, chain: dict | None) -> bool:
    if chain is None:
        return recorded is None
    return recorded is not None and all(recorded.get(k) == chain[k] for k in
                                        ("adapter_weights_file_sha256", "adapter_sha256", "train_meta_sha256"))


def scoring_state(job: Job, chain: dict | None, stage: str, items_sha: str | None = None) -> tuple[bool, str]:
    """(complete, reason) of the NLL or margin stage from its own metadata."""
    d, out_name, meta_name = ((NLL_DIR, NLL_OUT, NLL_META) if stage == "nll" else (MARGIN_DIR, MARGIN_OUT, MARGIN_META))
    meta = read_json(job.run_dir / d / meta_name)
    if meta is None:
        return False, f"no {meta_name}"
    if meta.get("status") != "complete":
        return False, f"{meta_name} status {meta.get('status')!r}"
    if meta.get("model_key") != job.model:
        return False, "another model"
    if not _chain_matches(meta.get("adapter"), chain):
        return False, "made with another adapter"
    inputs = meta.get("inputs") or {}
    if stage == "nll":
        if inputs.get("clean_eval_sha256") != cfg.sha256_file(cfg.CLEAN_EVAL):
            return False, "clean eval set changed"
        if meta.get("limit") != job.nll_limit:
            return False, f"limit {meta.get('limit')} instead of {job.nll_limit}"
    elif inputs.get("items_sha256") != items_sha:
        return False, "item file changed"
    out = job.run_dir / d / out_name
    if not out.is_file() or cfg.sha256_file(out) != (meta.get("output") or {}).get("sha256"):
        return False, "output file differs from its metadata"
    return True, "complete"


def generation_state(job: Job, chain: dict | None, prompts_sha: str) -> tuple[bool, str]:
    """(complete, reason) of the generation stage from the runner's stage_meta.json."""
    d = job.run_dir / GEN_DIR
    meta = read_json(d / GEN_STAGE_META)
    if meta is None:
        return False, f"no {GEN_STAGE_META}"
    if meta.get("status") != "complete":
        return False, f"{GEN_STAGE_META} status {meta.get('status')!r}"
    if meta.get("model_key") != job.model or not _chain_matches(meta.get("adapter"), chain):
        return False, "another model or adapter"
    if (meta.get("inputs") or {}).get("prompts_sha256") != prompts_sha:
        return False, "prompt file changed"
    out, gmeta = d / GEN_OUT, d / GEN_META
    if not out.is_file() or cfg.sha256_file(out) != meta.get("output_sha256"):
        return False, "output file differs from its stage metadata"
    if not gmeta.is_file() or cfg.sha256_file(gmeta) != meta.get("generate_meta_sha256"):
        return False, "generate.py metadata differs from the stage metadata"
    return True, "complete"


def generation_determinism_ok(gen_meta: dict) -> bool:
    """The deterministic mode was on, and no operation warned, in every segment that generate.py's metadata records
    (the last one and the earlier complete ones of a resumed output)."""
    records = [gen_meta.get("determinism")] + [s.get("determinism") for s in gen_meta.get("earlier_segments") or []]
    return all(bool(r) and bool(r.get("deterministic_algorithms")) and not r.get("warnings") for r in records)


# ── Generation output before a resume ───────────────────────────────────────────────
def truncate_for_resume(path: Path, batch_size: int, n_prompts: int, stamp: str) -> dict:
    """Cut a partial generation output back to a state generate.py --resume accepts at `batch_size`: complete JSON
    lines only (a kill can leave a partial line), and a multiple of `batch_size` lines unless every prompt is done.
    Every line generate.py writes is a prompt in its fixed order (longest first), so the kept lines are the first
    prompts of the plan of any batch size. The removed bytes are kept next to the file."""
    path = Path(path)
    data = path.read_bytes()
    pieces = data.split(b"\n")
    tail = pieces.pop()                       # b"" if the file ends with a newline
    good = []
    for ln in pieces:
        try:
            rec = json.loads(ln)
        except (json.JSONDecodeError, UnicodeDecodeError):
            break
        if not isinstance(rec, dict) or "id" not in rec:
            break
        good.append(ln)
    n = len(good)
    keep = n if n >= n_prompts else (n // batch_size) * batch_size
    new = b"".join(ln + b"\n" for ln in good[:keep])
    info = {"complete_lines": n, "kept_lines": keep, "bytes_before": len(data), "bytes_removed": len(data) - len(new),
            "partial_tail": bool(tail) or n < len(pieces), "removed_file": None, "removed_sha256": None}
    if new != data:
        removed = path.with_name(f"{path.name}.removed-{stamp}")
        removed_bytes = data[len(new):] if data.startswith(new) else data
        removed.write_bytes(removed_bytes)
        info["removed_sha256"] = hashlib.sha256(removed_bytes).hexdigest()
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(new)
        os.replace(tmp, path)
        info["removed_file"] = removed.name
    return info


def generation_ids(path: Path) -> list[str]:
    """The `id` field of every line (no other field is read)."""
    return [json.loads(line)["id"] for line in open(path, encoding="utf-8") if line.strip()]


def prompt_ids(path: Path) -> list[str]:
    return [r["id"] for r in gen.read_prompts(path)]


# ── Hash manifest ──────────────────────────────────────────────────────────────────
MANIFEST_HASH_KEYS = ("training_file", "initial_adapter", "adapter_weights_file", "train_meta", "nll_output",
                      "generation_output", "margin_output")
LEVEL1_HASH_KEY = ad.LEVEL1_HASH_KEY       # "level1_scores" in `sha256` (roadmap 2.18)
JUDGES_FIELD = ad.JUDGES_FIELD             # "judges": {candidate: {"variant", "revision", "rubric_sha256", "judge", "judge_detail"}}


def manifest_lines(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def append_manifest(path: Path, record: dict) -> tuple[int, bool]:
    """Append one line for a job (append-only). If the latest line for the same run directory has the same hashes
    (judge files included) and the same job, nothing is written and its line number is returned; otherwise the new
    line names it in `supersedes`. Returns (line number, written)."""
    path = Path(path)
    lines = manifest_lines(path)
    previous = [ln for ln in lines if ln.get("run_dir") == record["run_dir"]]
    last = previous[-1] if previous else None
    if last is not None and last.get("sha256") == record["sha256"] and last.get(JUDGES_FIELD) == record.get(JUDGES_FIELD) \
            and last.get("job") == record["job"]:
        return last["line"], False
    record = {**record, "line": len(lines) + 1, "supersedes": last["line"] if last else None}
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        raise QueueStopped(f"{path}: last line has no newline; the manifest needs a person")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, text.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return record["line"], True


# ── Machine record ─────────────────────────────────────────────────────────────────
# Printed by the python of the GPU stages' environment: versions of its ROCm packages and of torch, and the HIP version
# torch was built with (torch/version.py is read as text: torch is not imported). One line: `conda run` refuses
# arguments with newlines.
MACHINE_PROBE_TAG = "MACHINE_PROBE "
MACHINE_PROBE = (
    "import importlib.metadata as m, json, re; "
    "v = {(d.metadata['Name'] or '').lower().replace('_', '-'): d.version for d in m.distributions()}; "
    "t = m.distribution('torch').locate_file('torch/version.py').read_text() if 'torch' in v else ''; "
    "h = re.search(r\"^hip\\b[^=]*= *'([^']+)'\", t, re.M); "
    f"print({MACHINE_PROBE_TAG!r} + json.dumps({{'packages': {{k: x for k, x in v.items() if k == 'torch' or k.startswith('rocm')}}, "
    "'hip': h.group(1) if h else None}))")


class Unreadable(Exception):
    """A value of the machine record cannot be read; the message is the reason that is recorded (written here, never
    the text of a command or of an exception, which can hold paths)."""


def private_names() -> tuple[str, ...]:
    """User name, host name and home directory of this machine: a value that holds one of them is not recorded."""
    names = {os.environ.get("USER"), os.environ.get("LOGNAME"), socket.gethostname(), socket.gethostname().split(".")[0],
             str(Path.home())}
    try:
        names.add(pwd.getpwuid(os.getuid()).pw_name)
    except KeyError:
        pass
    return tuple(sorted(n for n in names if n))


def is_private(value, names: tuple[str, ...]) -> bool:
    """A home path, or one of `names` as a whole word, in any string of a value."""
    if isinstance(value, dict):
        return any(is_private(x, names) for kv in value.items() for x in kv)
    if isinstance(value, (list, tuple)):
        return any(is_private(x, names) for x in value)
    if not isinstance(value, str):
        return False
    return bool(re.search(r"/(home|users|root)\b", value, re.I)) or any(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", value, re.I) for n in names)


def run_text(argv: list[str]) -> str:
    """Standard output of a command of the machine record. Raises Unreadable; its error output is never used."""
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=MACHINE_TIMEOUT_S, env={**os.environ, "PYTHONNOUSERSITE": "1"})
    except subprocess.TimeoutExpired:
        raise Unreadable(f"the command did not end within {MACHINE_TIMEOUT_S} s") from None
    except OSError as e:
        raise Unreadable(f"the command cannot be started ({type(e).__name__})") from None
    if p.returncode != 0:
        raise Unreadable(f"the command ended with exit code {p.returncode}")
    return p.stdout.decode("utf-8", errors="replace")


def file_text(path: Path) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        raise Unreadable("the file does not exist") from None
    except OSError as e:
        raise Unreadable(f"the file cannot be read ({type(e).__name__})") from None
    if not text:
        raise Unreadable("the file is empty")
    return text


def rocminfo_gpus(text: str) -> list[dict]:
    """The agents of type GPU of a rocminfo output: {"name" (the ISA, gfx1030), "marketing_name"}."""
    gpus = []
    for block in re.split(r"(?m)^Agent \d+\s*$", text)[1:]:
        fields: dict = {}
        for k, v in re.findall(r"(?m)^\s+(Name|Marketing Name|Device Type):[ \t]*(.*?)\s*$", block):
            fields.setdefault(k, v)                      # the first `Name` is the agent's, later ones are its ISAs
        if fields.get("Device Type") == "GPU":
            gpus.append({"name": fields.get("Name"), "marketing_name": fields.get("Marketing Name")})
    return gpus


def read_machine(fs: Path = Path("/"), run=run_text, names: tuple[str, ...] | None = None) -> dict:
    """The machine this process runs on: {field: {"value", "source"}}, and {"value": null, "source", "reason"} for a
    value that cannot be read. `fs` (root of the file system), `run` (argv -> output) and `names` (private_names) are
    replaced in the tests. Nothing here allocates GPU memory or needs the GPU lock. Every GPU of the machine that the
    kernel or rocminfo shows is listed. Holds no quantity that changes while the machine does not (free memory, clocks,
    temperatures), so that two readings on one machine are equal."""
    fs = Path(fs)
    names = private_names() if names is None else names
    env_cmd = [conda_exe(), "run", "--no-capture-output", "-n", CONDA_ENV]
    in_env = f"conda run -n {CONDA_ENV}"
    cache: dict = {}

    def once(key, fn):
        """One call per command, whatever the number of values read from it."""
        if key not in cache:
            try:
                cache[key] = (fn(), None)
            except Unreadable as e:
                cache[key] = (None, str(e))
        out, why = cache[key]
        if why:
            raise Unreadable(why)
        return out

    def rocminfo() -> str:
        return once("rocminfo", lambda: run([*env_cmd, "rocminfo"]))

    def gpus() -> list[dict]:
        found = rocminfo_gpus(rocminfo())
        if not found:
            raise Unreadable("the command shows no GPU")
        return found

    def gpu_names(key: str) -> list[str]:
        values = [g[key] for g in gpus()]
        if not all(values):
            raise Unreadable("the command does not show it for every GPU")
        return values

    def hsa() -> str:
        m = re.search(r"(?m)^Runtime Version:\s*(\S+)", rocminfo())
        if not m:
            raise Unreadable("the command does not show it")
        return m.group(1)

    def probe() -> dict:
        def read():
            for line in run([*env_cmd, "python", "-c", MACHINE_PROBE]).splitlines():
                if line.startswith(MACHINE_PROBE_TAG):
                    return json.loads(line[len(MACHINE_PROBE_TAG):])
            raise Unreadable("the command printed no result")
        return once("probe", read)

    def packages() -> dict:
        """torch and the ROCm packages. The device packages (one per GPU architecture, 26 in the frozen environment)
        are one item with their distinct versions, so that the value needs no other reading."""
        device, out, versions = "rocm-sdk-device-", {}, set()
        for k, v in sorted(probe()["packages"].items()):
            if k.startswith(device):
                versions.add(v)
            else:
                out[k] = v
        if versions:
            out[device + "*"] = ", ".join(sorted(versions))
        if not any(k.startswith("rocm") for k in out):
            raise Unreadable("the environment has no package named rocm*")
        return out

    def hip() -> str:
        if not probe()["hip"]:
            raise Unreadable("torch is not installed or names no HIP version")
        return probe()["hip"]

    def cards() -> list[Path]:
        """/sys/class/drm/card<N>/device of the AMD GPUs, in the order of N."""
        found = [(int(m.group(1)), c / "device") for c in (fs / "sys/class/drm").glob("card*")
                 if (m := re.fullmatch(r"card(\d+)", c.name))]
        out = []
        for _n, d in sorted(found):
            try:
                if file_text(d / "vendor").lower() == "0x1002":
                    out.append(d)
            except Unreadable:
                continue
        if not out:
            raise Unreadable("no AMD GPU in /sys/class/drm")
        return out

    def pci() -> list[dict]:
        def ident(d: Path, name: str) -> str | None:
            try:
                return file_text(d / name).lower().removeprefix("0x")
            except Unreadable:
                return None
        return [{k: ident(d, k) for k in ("vendor", "device", "subsystem_vendor", "subsystem_device", "revision")}
                for d in cards()]

    def drivers() -> list[str]:
        links = [d / "driver" for d in cards()]
        if not all(os.path.islink(x) for x in links):
            raise Unreadable("a GPU has no kernel driver bound to it")
        return [Path(os.readlink(x)).name for x in links]

    def cpu() -> str:
        m = re.search(r"(?m)^model name\s*:\s*(.+?)\s*$", file_text(fs / "proc/cpuinfo"))
        if not m:
            raise Unreadable("the file has no `model name`")
        return m.group(1)

    card = "/sys/class/drm/card*/device/"
    fields = {
        "kernel_release": ("/proc/sys/kernel/osrelease", lambda: file_text(fs / "proc/sys/kernel/osrelease")),
        "cpu_model": ("/proc/cpuinfo", cpu),
        "gpu_model": (f"{in_env} rocminfo", lambda: gpu_names("marketing_name")),
        "gpu_isa": (f"{in_env} rocminfo", lambda: gpu_names("name")),
        "gpu_pci_ids": (card + "{vendor,device,subsystem_vendor,subsystem_device,revision}", pci),
        "gpu_vram_bytes": (card + "mem_info_vram_total",
                           lambda: [int(file_text(d / "mem_info_vram_total")) for d in cards()]),
        "gpu_driver": (card + "driver", drivers),
        # `version` exists only for a driver that declares one (the out-of-tree amdgpu-dkms); the driver of the kernel
        # tree is identified by the kernel release and by srcversion, a hash of its sources
        "gpu_driver_version": ("/sys/module/amdgpu/version", lambda: file_text(fs / "sys/module/amdgpu/version")),
        "gpu_driver_srcversion": ("/sys/module/amdgpu/srcversion",
                                  lambda: file_text(fs / "sys/module/amdgpu/srcversion")),
        "hsa_runtime_version": (f"{in_env} rocminfo", hsa),
        "rocm_packages": (f"{in_env} python (importlib.metadata)", packages),
        "torch_hip_version": (f"{in_env} python (torch/version.py)", hip),
    }
    record = {}
    for name, (source, read) in fields.items():
        try:
            value, why = read(), None
            if is_private(value, names):
                value, why = None, "the text read holds a user name, a host name or a home path: not recorded"
        except Unreadable as e:
            value, why = None, str(e)
        except Interrupted:
            raise
        except Exception as e:                       # an output of an unexpected shape: recorded, never a failed job
            value, why = None, f"the text read has an unexpected shape ({type(e).__name__})"
        record[name] = {"value": value, "source": source, **({"reason": why} if why else {})}
    return record


def machine_values(record: dict) -> dict:
    return {k: (v.get("value") if isinstance(v, dict) else None) for k, v in record.items()}


def same_value(a, b) -> bool:
    """No known part of the two values differs: a null, alone or inside a list or an object, is unknown."""
    if a is None or b is None:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_value, a, b))
    return a == b


def same_machine(a: dict, b: dict) -> bool:
    va, vb = machine_values(a), machine_values(b)
    return all(same_value(va.get(k), vb.get(k)) for k in va.keys() | vb.keys())


def fill_value(a, b):
    """`a` with its nulls taken from `b` (two values for which same_value is true)."""
    if a is None or b is None:
        return b if a is None else a
    if isinstance(a, dict):
        return {k: fill_value(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [fill_value(x, y) for x, y in zip(a, b)]
    return a


def fill_record(a: dict, b: dict) -> dict:
    """Record `a` with its nulls taken from record `b` of the same machine, each value with its source."""
    out = {}
    for k in [*a, *(x for x in b if x not in a)]:
        ca, cb = ({} if not isinstance(r.get(k), dict) else r[k] for r in (a, b))
        cell = cb if ca.get("value") is None and cb.get("value") is not None else ca or cb
        out[k] = {**cell, "value": fill_value(ca.get("value"), cb.get("value"))}
    return out


def machine_path(run_dir: Path) -> Path:
    return Path(run_dir).parent / f"{Path(run_dir).name}{MACHINE_SUFFIX}"


def machine_entries(run_dir: Path) -> list[dict]:
    """The entries of the machine file of a run directory; [] if there is none, it cannot be read or it is not one."""
    try:
        doc = json.loads(machine_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):                    # ValueError: not JSON, or not UTF-8
        return []
    entries = doc.get("machines") if isinstance(doc, dict) else None
    ok = isinstance(entries, list) and all(isinstance(e, dict) and isinstance(e.get("record"), dict)
                                           and isinstance(e.get("stages"), dict) for e in entries)
    return entries if ok else []


def note_machine(entries: list[dict], stage: str, record: dict, now: str) -> tuple[list[dict], bool]:
    """The entries with `stage` launched on the machine of `record`: in the entry of the same machine (the last one
    used, if the nulls of the record leave several), or in a new one. Returns (new entries, whether a machine was added
    to an earlier one). Writes nothing."""
    entries = json.loads(json.dumps(entries))
    same = [e for e in entries if same_machine(e["record"], record)]
    added = bool(entries) and not same
    if same:
        entry = max(reversed(same), key=lambda e: str(e.get("last_read_utc")))
        entry["record"] = fill_record(entry["record"], record)
    else:
        entry = {"first_read_utc": now, "stages": {}, "record": record}
        entries.append(entry)
    entry["last_read_utc"] = now
    entry["stages"].pop(stage, None)                 # so that the stages stay in the order of their last launch
    entry["stages"][stage] = now
    not_read = entry.pop("not_read", None)
    not_read = {k: v for k, v in not_read.items() if k != stage} if isinstance(not_read, dict) else {}
    nulls = [k for k, v in machine_values(record).items() if v is None]
    if nulls:
        not_read[stage] = nulls
    if not_read:
        entry["not_read"] = not_read
    return entries, added


def write_machine(run_dir: Path, entries: list[dict]) -> str | None:
    """Writes the machine file. Returns the name given to a file found in its place that was not one, if any."""
    path, aside = machine_path(run_dir), None
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not machine_entries(run_dir):       # not a machine file: kept aside, never overwritten
        aside = f"{path.name}.unreadable-{time.time_ns()}"
        os.replace(path, path.with_name(aside))
    tr.write_json_atomic(path, {"machines": entries})
    return aside


# ── Runner ─────────────────────────────────────────────────────────────────────────
def conda_exe() -> str:
    return os.environ.get("CONDA_EXE") or shutil.which("conda") or str(Path.home() / "miniconda3" / "bin" / "conda")


def default_prefix() -> list[str]:
    """GPU stages: under the GPU lock, in the frozen environment."""
    return ["flock", str(cfg.GPU_LOCK), conda_exe(), "run", "--no-capture-output", "-n", CONDA_ENV, "python"]


def default_cpu_prefix() -> list[str]:
    """The Level-1 stage: no GPU lock, the CPU environment of the analysis (the one `analyze.py score` runs in)."""
    return [conda_exe(), "run", "--no-capture-output", "-n", CPU_ENV, "python"]


def pgid_alive(pgid: int | None) -> bool:
    if not pgid:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Runner:
    def __init__(self, queue: Queue, out_dir: Path | None = None, prefix: list[str] | None = None,
                 scripts_dir: Path = cfg.SCRIPTS_DIR, backup_cmd: list[str] | None = None,
                 root: Path = cfg.ROOT, recheck=None, cpu_prefix: list[str] | None = None, machine_reader=None):
        self.q = queue
        self.out = Path(out_dir) if out_dir else cfg.QUEUES_DIR / queue.name
        self.prefix = default_prefix() if prefix is None else prefix
        self.cpu_prefix = default_cpu_prefix() if cpu_prefix is None else cpu_prefix
        self.scripts_dir = Path(scripts_dir)
        self.backup_cmd = [str(BACKUP_SCRIPT), "after-run"] if backup_cmd is None else backup_cmd
        self.root = Path(root)
        self.recheck = recheck            # callable(job) -> None before every job; default: inputs and code state
        self.machine_reader = read_machine if machine_reader is None else machine_reader     # () -> record
        self.machine_read: dict[str, dict] = {}         # job id -> the record this runner read for it
        self.machine_known: dict[str, list[dict]] = {}  # job id -> the entries of its machine file, written or not
        self.proc: subprocess.Popen | None = None
        self.interrupted = False
        self.status: dict = {}
        self._lock_fd = None

    # status and log
    def log(self, msg: str) -> None:
        line = f"{utc_now()} {msg}"
        print(line, flush=True)
        with open(self.out / "queue.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_status(self) -> None:
        self.status["updated_utc"] = utc_now()
        tr.write_json_atomic(self.out / "status.json", self.status)

    def stage_status(self, job: Job, stage: str) -> dict:
        return self.status["jobs"].setdefault(job.id, {"stages": {}})["stages"].setdefault(
            stage, {"state": "pending", "attempts": []})

    def start(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "logs").mkdir(exist_ok=True)
        self._lock_fd = os.open(self.out / "runner.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise QueueRefused(f"another runner holds {rel(self.out / 'runner.lock')}") from e
        old = read_json(self.out / "status.json") or {}
        cur = old.get("current") or {}
        if pgid_alive(cur.get("pgid")):
            raise QueueRefused(f"a stage of an earlier runner is still running ({cur.get('job')}/{cur.get('stage')}, "
                               f"process group {cur.get('pgid')}): wait for it or stop it first")
        self.status = {"queue": self.q.name, "queue_file": rel(self.q.path, self.root), "queue_sha256": self.q.sha256,
                       "runner_pid": os.getpid(), "started_utc": utc_now(), "state": "running", "stop_reason": None,
                       "current": None, "code_state": self.q.code_state, "jobs": old.get("jobs", {}),
                       "earlier_runners": old.get("earlier_runners", []) + (
                           [{k: old.get(k) for k in ("runner_pid", "started_utc", "updated_utc", "state",
                                                     "stop_reason", "queue_sha256")}] if old else [])}
        self.save_status()

    def _signal(self, signum, frame):
        self.interrupted = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise Interrupted(signal.Signals(signum).name)

    def log_path(self, job: Job, stage: str, attempt: int) -> Path:
        return self.out / "logs" / f"{job.id}__{stage}__{attempt}.log"

    def stage_prefix(self, stage: str) -> list[str]:
        """The Level-1 stage runs on the CPU outside the GPU lock; every other stage under the lock."""
        return self.cpu_prefix if stage == LEVEL1_STAGE else self.prefix

    def launch(self, job: Job, stage: str, argv: list[str], attempt: int) -> tuple[int, Path, float]:
        """Run one stage command under its prefix (GPU lock and frozen env, or the CPU env), in its own process
        group, output to a log."""
        log_path = self.log_path(job, stage, attempt)
        env = {**os.environ, "PYTHONNOUSERSITE": "1"}
        cmd = [*self.stage_prefix(stage), *argv]
        t0 = time.time()
        with open(log_path, "ab") as log:
            log.write(f"# {utc_now()} {' '.join(cmd)}\n".encode())
            log.flush()
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env,
                                         cwd=str(self.root))
            self.status["current"] = {"job": job.id, "stage": stage, "attempt": attempt, "pid": self.proc.pid,
                                      "pgid": self.proc.pid, "started_utc": utc_now(), "log": rel(log_path, self.root)}
            self.save_status()
            try:
                rc = self.proc.wait()
            except Interrupted:
                self._stop_group(self.proc)
                raise
            finally:
                self.proc = None
        self.status["current"] = None
        self.save_status()
        return rc, log_path, time.time() - t0

    @staticmethod
    def _stop_group(proc: subprocess.Popen) -> None:
        deadline = time.time() + TERM_GRACE_S
        # proc.poll() reaps the group leader (our child); a zombie leader would keep the group "alive"
        while time.time() < deadline and (proc.poll() is None or pgid_alive(proc.pid)):
            time.sleep(0.5)
        if pgid_alive(proc.pid):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass

    def script(self, stage: str) -> str:
        return str(self.scripts_dir / SCRIPTS[stage])

    # stage commands
    def train_argv(self, job: Job, overwrite: bool) -> list[str]:
        argv = [self.script("train"), "--model", job.model, "--data", str(job.data), "--subdir", job.subdir]
        if job.max_steps is not None:
            argv += ["--max-steps", str(job.max_steps)]
        if job.learning_rate is not None:
            argv += ["--learning-rate", repr(job.learning_rate)]
        return argv + (["--overwrite"] if overwrite else [])

    def scoring_argv(self, job: Job, stage: str) -> list[str]:
        out = job.run_dir / (NLL_DIR if stage == "nll" else MARGIN_DIR)
        argv = [self.script(stage)] + (["score"] if stage == "margin" else []) + [
            "--model", job.model, "--out-dir", str(out)]
        if job.kind == "run":
            argv += ["--run-dir", str(job.run_dir)]
        if stage == "nll" and job.nll_limit is not None:
            argv += ["--limit", str(job.nll_limit)]
        if stage == "margin":
            argv += ["--items", str(self.q.margin_items.file)]
        return argv

    def gen_argv(self, job: Job, batch: int, resume: bool) -> list[str]:
        argv = [self.script("generation"), "--model", job.model, "--prompts", str(self.q.generation_inputs.file),
                "--out", str(job.run_dir / GEN_DIR / GEN_OUT), "--batch-size", str(batch)]
        if job.kind == "run":
            argv += ["--adapter", str(job.run_dir / tr.ADAPTER_NAME)]
        return argv + (["--resume"] if resume else [])

    def level1_argv(self, job: Job) -> list[str]:
        return [self.script("level1"), "score-run", "--run-dir", str(job.run_dir), "--root", str(self.root)]

    def judge_argv(self, job: Job, candidate: str) -> list[str]:
        return [self.script("judge"), "run", "--candidate", candidate, "--variant", cfg.JUDGE_VARIANT[candidate],
                "--run-dir", str(job.run_dir), "--root", str(self.root)]

    # the labelling stages: state from their own metadata on disk
    def judge_dir(self, job: Job, candidate: str) -> Path:
        return J.out_dir_of(job.run_dir, candidate, cfg.JUDGE_VARIANT[candidate])

    def call_file_path(self, key: str) -> Path:
        """A file of judge.call_files() (key: path relative to the repository) as the runner finds it: a file of
        scripts/ in the folder of the stage scripts, any other file under the root."""
        parts = Path(key).parts
        return self.scripts_dir.joinpath(*parts[1:]) if parts[0] == "scripts" else self.root / key

    def level1_state(self, job: Job) -> tuple[bool, str]:
        """(complete, reason) of the Level-1 stage: analysis_data.level1_state against the generation file, the
        scorer, the generation inputs and the test sets now on disk."""
        gen_file = job.run_dir / GEN_DIR / GEN_OUT
        try:
            tests = ad.TestMeta(self.root / ad.TEST_REL)
            return ad.level1_state(job.run_dir, cfg.sha256_file(gen_file), cfg.sha256_file(self.scripts_dir / SCORER_SCRIPT),
                                   self.q.generation_inputs.sha256, tests.files)
        except (ad.AnalysisRefused, OSError) as e:
            return False, f"cannot be checked ({e})"

    def judge_state(self, job: Job, candidate: str) -> tuple[bool, str]:
        """(complete, reason) of the judge stage of one candidate, from its judge_meta.json (see the docstring)."""
        d = self.judge_dir(job, candidate)
        meta = read_json(d / J.META_NAME)
        if not isinstance(meta, dict):
            return False, f"no {J.META_NAME}"
        if meta.get("status") != "complete" or meta.get("command") != "run":
            return False, f"{J.META_NAME} is not that of a complete `run` job"
        want = judge_settings(candidate)
        got = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
        diff = [k for k, v in want.items() if got.get(k) != v]
        diff += [k for k in ("candidate", "hf_id", "revision", "variant") if meta.get(k) != want[k]]
        if diff:
            return False, f"made with other judge settings ({', '.join(sorted(set(diff)))})"
        src = meta.get("source") if isinstance(meta.get("source"), dict) else {}
        if src.get("judged_model_key") != job.model:
            return False, "made for another model"
        gen_file, level1 = job.run_dir / GEN_DIR / GEN_OUT, ad.level1_paths(job.run_dir)[0]
        if not gen_file.is_file() or src.get("generation_sha256") != cfg.sha256_file(gen_file):
            return False, "made from another generation file"
        if not level1.is_file() or src.get("level1_sha256") != cfg.sha256_file(level1):
            return False, "made from another Level-1 file"
        try:
            # the judge also reads what the scorer never reads (the CDMG reference, the key record): the test sets
            # and the inputs are compared here, not only through the Level-1 file (decisions batch 40, 2a)
            tests = ad.TestMeta(self.root / ad.TEST_REL).files
            inputs = cfg.sha256_file(self.root / ad.EVAL_INPUTS_REL)
            rubric, script = cfg.sha256_file(self.scripts_dir / RUBRIC_FILE), cfg.sha256_file(self.script("judge"))
            bench = cfg.sha256_file(self.scripts_dir / BENCH_CONFIG)
            files = {k: cfg.sha256_file(self.call_file_path(k)) for k in J.call_files()}
        except (ad.AnalysisRefused, OSError) as e:
            return False, f"cannot be checked ({e})"
        if src.get("test_files_sha256") != tests:
            return False, "made from other test sets than those on disk"
        if src.get("inputs_sha256") != inputs:
            return False, f"made from other generation inputs than {ad.EVAL_INPUTS_REL}"
        if (meta.get("rubric") or {}).get("sha256") != rubric:
            return False, f"made with another rubric than {RUBRIC_FILE} as it is now"
        if meta.get("script_sha256") != script:
            return False, f"made by another {SCRIPTS['judge']} than the one on disk"
        if meta.get("bench_config_sha256") != bench:
            return False, f"made with another {BENCH_CONFIG} than the one on disk"
        recorded = meta.get("call_files_sha256")
        if not isinstance(recorded, dict):
            return False, "its metadata record no files that build the calls (`call_files_sha256`)"
        diff = sorted(k for k in set(files) | set(recorded) if recorded.get(k) != files.get(k))
        if diff:
            return False, f"made from other files that build the calls ({', '.join(diff)})"
        if not (meta.get("guard") or {}).get("identical"):
            return False, "its guard did not pass"
        det = meta.get("determinism")
        if not (isinstance(det, dict) and det.get("deterministic_algorithms") and not det.get("warnings")):
            return False, "its metadata do not show deterministic algorithms on without warnings"
        out = meta.get("output") if isinstance(meta.get("output"), dict) else {}
        for name, key in ((J.OUT_NAME, "judge_file"), (J.DETAIL_NAME, "detail_file")):
            f = d / name
            if not f.is_file() or cfg.sha256_file(f) != (out.get(key) or {}).get("sha256"):
                return False, f"{name} differs from its metadata"
        return True, "complete"

    # one job
    def stage_complete(self, job: Job, stage: str) -> tuple[bool, str]:
        if stage == "train":
            return train_state(job)
        if job.kind == "run" and not train_state(job)[0]:
            return False, "training not complete"
        chain = adapter_hashes(job)
        if stage == "generation":
            return generation_state(job, chain, self.q.generation_inputs.sha256)
        if stage in ("nll", "margin"):
            return scoring_state(job, chain, stage, self.q.margin_items.sha256)
        done, why = generation_state(job, chain, self.q.generation_inputs.sha256)
        if not done:
            return False, f"generation not complete ({why})"
        done, why = self.level1_state(job)
        if stage == LEVEL1_STAGE:
            return done, why
        if not done:
            return False, f"Level-1 scores not complete ({why})"
        return self.judge_state(job, judge_stage_candidate(stage))

    def run_job(self, job: Job) -> None:
        if job.kind == "base":
            job.run_dir.mkdir(parents=True, exist_ok=True)
        for stage in job.stages:
            done, why = self.stage_complete(job, stage)
            st = self.stage_status(job, stage)
            if done:
                st["state"] = "complete"
                self.log(f"{job.id}: {stage} complete on disk, skipped")
                self.save_status()
                continue
            self.log(f"{job.id}: {stage} not complete ({why})")
            self.run_stage(job, stage)

    def record_machine(self, job: Job, stage: str) -> None:
        """Before a GPU stage: read the machine (once per job, and again while a value is null) and write it with the
        stage in the job's machine file. Never stops the queue: an error is logged (decisions batch 51, 4a). A signal
        interrupts the runner as anywhere else."""
        try:
            record = self.machine_read.get(job.id)
            if record is None or None in machine_values(record).values():
                new = self.machine_reader()
                record = fill_record(new, record) if record is not None and same_machine(new, record) else new
                self.machine_read[job.id] = record
            known = self.machine_known.get(job.id)
            known, added = note_machine(machine_entries(job.run_dir) if known is None else known, stage, record, utc_now())
            self.machine_known[job.id] = known          # for the manifest line, even if the file cannot be written
            if added:
                self.log(f"{job.id}: {stage} runs on another machine than the one already recorded for this job; both "
                         f"are kept in {rel(machine_path(job.run_dir), self.root)}")
            aside = write_machine(job.run_dir, known)
            if aside:
                self.log(f"{job.id}: the machine file could not be read as one; kept as {aside}")
        except Interrupted:
            raise
        except Exception as e:
            self.log(f"{job.id}: machine record of {stage} not complete ({type(e).__name__}: {e}); the stage is "
                     f"launched all the same")

    def run_stage(self, job: Job, stage: str) -> None:
        if stage != LEVEL1_STAGE:
            self.record_machine(job, stage)
        st = self.stage_status(job, stage)
        failures = 0
        batch = None
        candidate = judge_stage_candidate(stage)
        while True:
            attempt = len(st["attempts"]) + 1
            prep: dict = {}
            if stage == "train":
                # a complete run of another specification is replaced (train_run.py moves it aside)
                complete_other = (read_json(job.run_dir / tr.META_NAME) or {}).get("status") == "complete"
                argv = self.train_argv(job, overwrite=complete_other)
                prep["overwrite"] = complete_other
            elif stage == "generation":
                batch, prep = self.prepare_generation(job, batch)
                argv = self.gen_argv(job, batch, prep["resume"])
            elif stage == LEVEL1_STAGE:
                argv = self.level1_argv(job)          # analyze.py moves files that are not up to date aside itself
            elif candidate is not None:
                prep = self.prepare_judge(job, candidate)
                argv = self.judge_argv(job, candidate)
            else:
                adapter_hashes(job)
                out = job.run_dir / (NLL_DIR if stage == "nll" else MARGIN_DIR)
                if out.exists():
                    moved = tr.supersede(out, "failed" if not (out / (NLL_META if stage == "nll" else MARGIN_META))
                                         .exists() else "stale")
                    prep["moved_aside"] = rel(moved, self.root)
                argv = self.scoring_argv(job, stage)
            rec = {"attempt": attempt, "started_utc": utc_now(), **prep}
            st["attempts"].append(rec)
            st["state"] = "running"
            self.save_status()
            self.log(f"{job.id}: {stage} attempt {attempt} starts" + (f" (batch {batch})" if batch else ""))
            seq = None
            if stage == "generation":
                rec["log"] = rel(self.log_path(job, stage, attempt), self.root)
                seq = self.start_gen_attempt(job, rec, batch)     # the inputs are on disk before the stage starts
            try:
                rc, log_path, secs = self.launch(job, stage, argv, attempt)
            except Interrupted:
                if seq is not None:
                    self.end_gen_attempt(job, seq, {"ended_utc": utc_now(), "exit_code": None, "interrupted": True})
                raise
            rec.update(ended_utc=utc_now(), seconds=round(secs, 1), exit_code=rc, log=rel(log_path, self.root))
            if stage == "generation":
                rec["allocator_oom_warnings"] = count_alloc_warnings(log_path)
                self.end_gen_attempt(job, seq, {k: rec[k] for k in ("ended_utc", "seconds", "exit_code",
                                                                    "allocator_oom_warnings")})
            complete, why = False, "exit code != 0"
            if rc == 0:
                if stage == "generation":
                    complete, why = self.finalize_generation(job)
                else:
                    complete, why = self.stage_complete(job, stage)
            if complete:
                rec["outcome"] = "complete"
                st["state"] = "complete"
                self.save_status()
                self.log(f"{job.id}: {stage} complete in {secs:.0f}s")
                return
            if rc == EXIT_REFUSED:
                rec["outcome"] = "refused"
                st["state"] = "refused"
                self.save_status()
                raise QueueStopped(f"{job.id}: {stage} refused an input (exit 2), see {rel(log_path, self.root)}")
            failures += 1
            if stage == "generation" and rc == gen.OOM_EXIT:
                rec["outcome"] = "out_of_memory"
                batch = OOM_BATCH[job.model]
            elif candidate is not None and (rc == EXIT_GUARD or (self.judge_dir(job, candidate) / JUDGE_FAILED).exists()):
                # never resumed: the output of this attempt is moved aside now, and the next attempt starts again
                failed = read_json(self.judge_dir(job, candidate) / JUDGE_FAILED)
                status = failed.get("status") if isinstance(failed, dict) else None
                guard = rc == EXIT_GUARD or status == "guard_failed"
                rec["outcome"] = "guard failure" if guard else f"{status or 'failed check'}"
                rec["moved_aside"] = self.set_aside_judge(job, candidate, "guard-failed" if guard else "determinism-failed")
            else:
                rec["outcome"] = {0: f"no complete metadata ({why})", EXIT_GUARD: "guard failure",
                                  EXIT_OOM: "out_of_memory"}.get(rc, "crash or failed check")
            st["state"] = "failed"
            self.save_status()
            self.log(f"{job.id}: {stage} attempt {attempt} failed: exit {rc}, {rec['outcome']}")
            if failures >= 2:
                raise QueueStopped(f"{job.id}: {stage} failed twice (last: exit {rc}, {rec['outcome']}), see "
                                   f"{rel(log_path, self.root)}")

    # judge stage
    def set_aside_judge(self, job: Job, candidate: str, why: str) -> str | None:
        """Move a candidate's output directory to judge/<candidate>/_superseded/<variant>.<why>-<UTC time>."""
        moved = J.set_aside(self.judge_dir(job, candidate), why)
        return rel(moved, self.root) if moved else None

    def prepare_judge(self, job: Job, candidate: str) -> dict:
        """Before an attempt (the stage is not complete): an output whose guard or deterministic mode failed
        (judge_failed.json, left by an earlier runner) or a complete output of other inputs is moved aside; a partial
        output is left to judge.py's own resume, which keeps its whole batches if they were made from the same calls
        and settings and sets it aside otherwise. Reads no output content (the line count of the partial file)."""
        d = self.judge_dir(job, candidate)
        prep: dict = {"resume": False}
        if not d.exists():
            return prep
        why = None
        if (d / JUDGE_FAILED).exists():
            failed = read_json(d / JUDGE_FAILED)
            why = "guard-failed" if isinstance(failed, dict) and failed.get("status") == "guard_failed" \
                else "determinism-failed"
        elif (d / J.META_NAME).exists():
            why = "stale"
        if why:
            prep["moved_aside"] = self.set_aside_judge(job, candidate, why)
            return prep
        partial = d / J.PARTIAL_NAME
        if partial.exists():
            with open(partial, "rb") as f:
                prep["partial_lines"] = sum(1 for _ in f)
            prep["resume"] = True
        return prep

    # generation stage
    def gen_attempts(self, job: Job) -> list[dict]:
        """The generation attempts on this output, from attempts.jsonl: a "start" line (inputs, batch size, resume,
        cut) written and synced before the stage starts, and an "end" line when it returns. An attempt without an end
        line, or ended by a signal, has `interrupted: true` and no exit code."""
        p = job.run_dir / GEN_DIR / GEN_ATTEMPTS
        if not p.exists():
            return []
        attempts: dict[int, dict] = {}
        for x in open(p, encoding="utf-8"):
            if not x.strip():
                continue
            try:
                ev = json.loads(x)
            except json.JSONDecodeError:            # a line cut by a hard kill: the attempt it would end stays open
                continue
            kind, seq = ev.pop("event", None), ev.get("seq")
            if kind == "start":
                attempts[seq] = {**ev, "exit_code": None, "interrupted": True}
            elif kind == "end" and seq in attempts:
                attempts[seq].update(ev)
                attempts[seq]["interrupted"] = bool(ev.get("interrupted", False))
        return [attempts[k] for k in sorted(attempts)]

    def gen_inputs(self, job: Job) -> dict:
        chain = adapter_hashes(job)
        return {"prompts_sha256": self.q.generation_inputs.sha256,
                "adapter_weights_file_sha256": chain["adapter_weights_file_sha256"] if chain else None,
                "train_meta_sha256": chain["train_meta_sha256"] if chain else None}

    def prepare_generation(self, job: Job, batch: int | None) -> tuple[int, dict]:
        """Decide the batch size and whether to resume; move aside an output that cannot be resumed."""
        d = job.run_dir / GEN_DIR
        out, gmeta = d / GEN_OUT, d / GEN_META
        inputs = self.gen_inputs(job)
        attempts = self.gen_attempts(job)
        if batch is None:
            # first attempt of this runner: the reduced batch if an earlier attempt on this output ran out of memory
            reduced = any(a.get("exit_code") == gen.OOM_EXIT for a in attempts)
            batch = OOM_BATCH[job.model] if reduced else cfg.GEN_BATCH_SIZE[job.model]
        prep: dict = {"batch_size": batch, "resume": False}
        if not d.exists():
            d.mkdir(parents=True)
            return batch, prep
        why = None
        meta = read_json(gmeta)
        if (d / GEN_STAGE_META).exists():
            why = "stale"                                   # a complete stage of other inputs
        elif meta is not None and not ((meta.get("sentinel_check") or {}).get("identical", True)
                                       and (meta.get("reproducibility_check") or {}).get("identical", True)):
            why = "guard-failed"
        elif meta is not None and not generation_determinism_ok(meta):
            why = "determinism-failed"                      # an operation warned, or the mode was off: not resumed
        elif out.exists() and (not attempts or attempts[-1].get("inputs") != inputs):
            why = "other-inputs"
        if why:
            moved = tr.supersede(d, why)
            d.mkdir(parents=True)
            prep["moved_aside"] = rel(moved, self.root)
            if why not in ("guard-failed", "determinism-failed"):   # new inputs: the default batch again
                batch = prep["batch_size"] = cfg.GEN_BATCH_SIZE[job.model]
            return batch, prep
        if out.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            n = len(prompt_ids(self.q.generation_inputs.file))
            prep["truncation"] = truncate_for_resume(out, batch, n, stamp)
            prep["resume"] = prep["truncation"]["kept_lines"] > 0
            if not prep["resume"]:
                out.unlink()
        return batch, prep

    @staticmethod
    def _append_synced(path: Path, obj: dict) -> None:
        cut = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
        with open(path, "a", encoding="utf-8") as f:
            f.write(("\n" if cut else "") + json.dumps(obj, sort_keys=True) + "\n")   # a line cut by a kill stays alone
            f.flush()
            os.fsync(f.fileno())

    def start_gen_attempt(self, job: Job, rec: dict, batch: int) -> int:
        """Write the start line of a generation attempt (its inputs) before the stage starts; returns its number."""
        d = job.run_dir / GEN_DIR
        d.mkdir(parents=True, exist_ok=True)
        seq = max([a["seq"] for a in self.gen_attempts(job)] + [0]) + 1
        line = {"event": "start", "seq": seq, "batch_size": batch, "inputs": self.gen_inputs(job),
                **{k: rec.get(k) for k in ("attempt", "started_utc", "resume", "truncation", "moved_aside", "log")}}
        self._append_synced(d / GEN_ATTEMPTS, line)
        return seq

    def end_gen_attempt(self, job: Job, seq: int, fields: dict) -> None:
        self._append_synced(job.run_dir / GEN_DIR / GEN_ATTEMPTS, {"event": "end", "seq": seq, **fields})

    def finalize_generation(self, job: Job) -> tuple[bool, str]:
        """After generate.py exits 0: check its metadata (inputs, adapter, guards) and that every prompt has exactly
        one line, then write stage_meta.json. Reads no response text."""
        d = job.run_dir / GEN_DIR
        out, gmeta_path = d / GEN_OUT, d / GEN_META
        meta = read_json(gmeta_path)
        if meta is None or not out.is_file():
            return False, "generate.py wrote no output or metadata"
        chain = adapter_hashes(job)
        problems = []
        if (meta.get("prompts") or {}).get("sha256") != self.q.generation_inputs.sha256:
            problems.append("prompt sha256 in generate.py metadata differs")
        if meta.get("model_key") != job.model or meta.get("revision") != cfg.MODELS[job.model].revision:
            problems.append("model or revision differs")
        got = (meta.get("adapter") or {}).get("sha256") if meta.get("adapter") else None
        if got != (chain["adapter_sha256"] if chain else None):
            problems.append("adapter directory sha256 in generate.py metadata differs from train_meta.json")
        for k in ("sentinel_check", "reproducibility_check"):
            if not (meta.get(k) or {}).get("identical"):
                problems.append(f"{k} not passed")
        if not generation_determinism_ok(meta):
            problems.append("generate.py metadata does not show deterministic algorithms on without warnings "
                            "in every segment")
        want = prompt_ids(self.q.generation_inputs.file)
        have = generation_ids(out)
        if sorted(have) != sorted(want) or len(have) != len(set(have)):
            problems.append(f"{len(have)} output lines for {len(want)} prompts")
        if problems:
            return False, "; ".join(problems)
        attempts = self.gen_attempts(job)
        segments = (meta.get("earlier_segments") or []) + [{k: meta.get(k) for k in ("created_utc", "timing")}]
        stage_meta = {
            "stage": "generation", "status": "complete", "model_key": job.model,
            "revision": cfg.MODELS[job.model].revision, "adapter": chain,
            "inputs": {"prompts": rel(self.q.generation_inputs.file, self.root),
                       "prompts_sha256": self.q.generation_inputs.sha256},
            "output": rel(out, self.root), "output_sha256": cfg.sha256_file(out), "rows": len(have),
            "generate_meta_sha256": cfg.sha256_file(gmeta_path),
            "batch_sizes_used": sorted({a["batch_size"] for a in attempts}),
            "out_of_memory_stops": sum(a.get("exit_code") == gen.OOM_EXIT for a in attempts),
            "interrupted_attempts": sum(bool(a.get("interrupted")) for a in attempts),
            "determinism": meta.get("determinism"),
            "allocator_oom_warnings": sum(a.get("allocator_oom_warnings") or 0 for a in attempts),
            "vram_reserved_peak_gb": meta.get("vram_reserved_peak_gb"), "vram_peak_gb": meta.get("vram_peak_gb"),
            "sentinel_check": meta.get("sentinel_check"), "reproducibility_check": meta.get("reproducibility_check"),
            "resumed": bool(meta.get("resumed")), "segments": segments, "attempts": attempts,
            "written_utc": utc_now(),
        }
        tr.write_json_atomic(d / GEN_STAGE_META, stage_meta)
        return generation_state(job, chain, self.q.generation_inputs.sha256)

    # after a job
    def manifest_record(self, job: Job) -> dict:
        chain = adapter_hashes(job)
        tmeta = read_json(job.run_dir / tr.META_NAME) if job.kind == "run" else None
        audit = job.audit or {}
        gstage = read_json(job.run_dir / GEN_DIR / GEN_STAGE_META) or {}
        nmeta = read_json(job.run_dir / NLL_DIR / NLL_META) or {}
        mmeta = read_json(job.run_dir / MARGIN_DIR / MARGIN_META) or {}
        state = tr.code_state(self.root)
        level1, judges = None, {}
        if job.labelled:            # the files on disk, which the completeness checks found equal to their metadata
            level1 = cfg.sha256_file(ad.level1_paths(job.run_dir)[0])
            for c in job.judges:
                d = self.judge_dir(job, c)
                jmeta = read_json(d / J.META_NAME) or {}
                judges[c] = {"variant": cfg.JUDGE_VARIANT[c], "revision": cfg.JUDGES[c].revision,
                             "rubric_sha256": (jmeta.get("rubric") or {}).get("sha256"),
                             "judge": cfg.sha256_file(d / J.OUT_NAME), "judge_detail": cfg.sha256_file(d / J.DETAIL_NAME)}
        return {
            "job": job.id, "queue": self.q.name, "kind": job.kind, "model": job.model,
            "revision": cfg.MODELS[job.model].revision, "run_dir": rel(job.run_dir, self.root),
            "condition": audit.get("condition"), "seed": audit.get("seed"), "clean_size": audit.get("clean_size"),
            "dose_a": audit.get("dose_a"), "dose_partner": audit.get("dose_partner"), "partner": audit.get("partner"),
            "learning_rate_override": job.learning_rate, "max_steps": job.max_steps, "nll_limit": job.nll_limit,
            "smoke": job.smoke, "commit": state["commit"], "code_clean": state["clean"],
            "train_commit": ((tmeta or {}).get("code_state") or {}).get("commit"),
            "utc": utc_now(),
            "sha256": {
                "training_file": job.data_sha256, "initial_adapter": (chain or {}).get("initial_adapter_sha256"),
                "adapter_weights_file": (chain or {}).get("adapter_weights_file_sha256"),
                "train_meta": (chain or {}).get("train_meta_sha256"),
                "nll_output": (nmeta.get("output") or {}).get("sha256"),
                "generation_output": gstage.get("output_sha256"),
                "margin_output": (mmeta.get("output") or {}).get("sha256"),
                LEVEL1_HASH_KEY: level1,
            },
            JUDGES_FIELD: judges,
            MACHINE_FIELD: self.machine_known.get(job.id) or machine_entries(job.run_dir),
            "inputs_sha256": {"clean_eval": (nmeta.get("inputs") or {}).get("clean_eval_sha256"),
                              "generation_inputs": self.q.generation_inputs.sha256,
                              "margin_items": self.q.margin_items.sha256},
        }

    def after_job(self, job: Job) -> None:
        rec = self.manifest_record(job)
        line, written = append_manifest(self.q.manifest, rec)
        js = self.status["jobs"].setdefault(job.id, {"stages": {}})
        js["manifest_line"] = line
        self.log(f"{job.id}: manifest line {line} " + ("appended" if written else "already present"))
        if not written and js.get("backup", {}).get("ok"):
            self.save_status()
            return
        if not self.q.backup:
            js["backup"] = {"ok": None, "skipped": "backup off in this smoke queue"}
            self.save_status()
            return
        t0 = time.time()
        log_path = self.out / "logs" / f"{job.id}__backup.log"
        try:
            with open(log_path, "ab") as log:
                rc = subprocess.run(self.backup_cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(self.root),
                                    timeout=BACKUP_TIMEOUT_S).returncode
        except (OSError, subprocess.TimeoutExpired) as e:
            rc = f"{type(e).__name__}: {e}"
        js["backup"] = {"ok": rc == 0, "exit_code": rc, "seconds": round(time.time() - t0, 1),
                        "log": rel(log_path, self.root), "utc": utc_now()}
        self.save_status()
        self.log(f"{job.id}: backup " + ("done" if rc == 0 else f"FAILED ({rc}); the queue goes on"))

    def default_recheck(self, job: Job) -> None:
        for name in ("generation_inputs", "margin_items"):
            f: InputFile = getattr(self.q, name)
            check_input_file({"file": str(f.file), "manifest": str(f.manifest)}, name, self.root)
        if job.kind == "run":
            try:
                inp = tr.resolve_inputs(job.data, self.q.assembled_dir, self.q.audit_dir)
            except tr.RunRefused as e:
                raise QueueRefused(f"{job.id}: {e}") from e
            if inp["file_sha256"] != job.data_sha256:
                raise QueueRefused(f"{job.id}: assembled file changed since the queue was validated")
        if not self.q.all_smoke:
            state = tr.code_state(self.root)
            try:
                tr.check_code_state(state)
            except tr.RunRefused as e:
                raise QueueRefused(f"code: {e}") from e
            if state["commit"] != self.q.code_state["commit"] or \
                    state["scripts_sha256"] != self.q.code_state["scripts_sha256"]:
                raise QueueRefused("the code changed since the queue started (new commit or key script)")

    def run(self) -> int:
        old_handlers = {s: signal.signal(s, self._signal) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            self.start()
            self.log(f"queue {self.q.name}: {len(self.q.jobs)} jobs, runner pid {os.getpid()}, "
                     f"commit {self.q.code_state.get('commit')}, code clean {self.q.code_state.get('clean')}, "
                     + (f"labels: Level 1 and judges {list(self.q.judges)}" if self.q.labelled
                        else "no Level-1 or judge stage (generation inputs are not the study's)"))
            for job in self.q.jobs:
                (self.recheck or self.default_recheck)(job)
                self.run_job(job)
                self.after_job(job)
            self.status["state"] = "finished"
            self.save_status()
            self.log(f"queue {self.q.name}: every job complete")
            return EXIT_OK
        except Interrupted as e:
            self.status.update(state="interrupted", stop_reason=f"signal {e}", current=None)
            for js in self.status.get("jobs", {}).values():
                for st in js["stages"].values():
                    if st["state"] == "running":
                        st["state"] = "interrupted"
                        if st["attempts"]:
                            st["attempts"][-1].update(outcome="interrupted", ended_utc=utc_now())
            self.save_status()
            self.log(f"queue {self.q.name}: interrupted by {e}; restart the runner to continue")
            return EXIT_INTERRUPTED
        except QueueStopped as e:
            self.status.update(state="stopped", stop_reason=str(e))
            self.save_status()
            self.log(f"queue {self.q.name}: STOPPED: {e}")
            return EXIT_FAILED
        except QueueRefused as e:
            if self.status:
                self.status.update(state="refused", stop_reason=str(e))
                self.save_status()
                self.log(f"queue {self.q.name}: REFUSED: {e}")
            else:
                print(f"REFUSED: {e}", file=sys.stderr)
            return EXIT_REFUSED
        finally:
            for s, h in old_handlers.items():
                signal.signal(s, h)
            if self._lock_fd is not None:
                os.close(self._lock_fd)


def count_alloc_warnings(log_path: Path) -> int:
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return sum(1 for line in f if ALLOC_WARNING.search(line))
    except OSError:
        return 0


# ── --status ───────────────────────────────────────────────────────────────────────
def print_status(queue: Queue, out_dir: Path | None = None, scripts_dir: Path = cfg.SCRIPTS_DIR,
                 root: Path = cfg.ROOT) -> int:
    """What is complete (from disk), running, failed and why, and the time per stage, without touching the GPU."""
    out = Path(out_dir) if out_dir else cfg.QUEUES_DIR / queue.name
    st = read_json(out / "status.json") or {}
    alive = False
    if st.get("runner_pid"):
        try:
            os.kill(st["runner_pid"], 0)
            alive = st.get("state") == "running"
        except ProcessLookupError:
            alive = False
    cur = st.get("current") or {}
    print(f"queue {queue.name}: {len(queue.jobs)} jobs; status file state {st.get('state')!r}"
          f"{' (runner alive, pid ' + str(st['runner_pid']) + ')' if alive else ''}; updated {st.get('updated_utc')}")
    if st.get("stop_reason"):
        print(f"  stop reason: {st['stop_reason']}")
    if cur:
        print(f"  running now: {cur.get('job')}/{cur.get('stage')} attempt {cur.get('attempt')} since "
              f"{cur.get('started_utc')} (process group {cur.get('pgid')}, alive {pgid_alive(cur.get('pgid'))}), "
              f"log {cur.get('log')}")
    runner = Runner(queue, out_dir=out, prefix=[], cpu_prefix=[], scripts_dir=scripts_dir, root=root)
    for job in queue.jobs:
        js = (st.get("jobs") or {}).get(job.id, {})
        print(f"- {job.id} ({job.kind}, {job.model}{', smoke' if job.smoke else ''}) -> {rel(job.run_dir)}"
              + (f"; manifest line {js.get('manifest_line')}" if js.get("manifest_line") else "")
              + (f"; backup {'ok' if js['backup'].get('ok') else js['backup']}" if js.get("backup") else ""))
        for stage in job.stages:
            try:
                done, why = runner.stage_complete(job, stage)
            except QueueStopped as e:
                done, why = False, str(e)
            s = (js.get("stages") or {}).get(stage, {})
            atts = s.get("attempts", [])
            secs = [a.get("seconds") for a in atts if a.get("seconds") is not None]
            last = atts[-1] if atts else {}
            line = f"    {stage:10s} {'COMPLETE' if done else 'not complete'}"
            if not done:
                line += f" ({why})"
            elif judge_stage_candidate(stage):         # call count and time of the judge job (never a label count)
                jm = read_json(runner.judge_dir(job, judge_stage_candidate(stage)) / J.META_NAME) or {}
                line += (f" ({(jm.get('counts') or {}).get('calls')} calls, judge "
                         f"{(jm.get('timing') or {}).get('judge_s') or 0:.0f}s in its last process)")
            if s:
                line += f"; recorded state {s.get('state')}"
            if atts:
                line += (f"; {len(atts)} attempt(s), time {sum(secs):.0f}s"
                         + (f", last exit {last.get('exit_code')} {last.get('outcome') or ''}".rstrip()))
                if last.get("batch_size"):
                    line += f", batch {last['batch_size']}"
                if last.get("allocator_oom_warnings"):
                    line += f", allocator OOM warnings {last['allocator_oom_warnings']}"
            print(line)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("queue", type=Path)
    p.add_argument("--status", action="store_true", help="print the state of the queue (no GPU) and exit")
    p.add_argument("--validate-only", action="store_true", help="validate the queue and exit")
    args = p.parse_args(argv)
    try:
        queue = load_queue(args.queue)
    except QueueRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    if args.status:
        return print_status(queue)
    if args.validate_only:
        print(f"queue {queue.name}: valid, {len(queue.jobs)} jobs "
              f"({sum(j.smoke for j in queue.jobs)} smoke); code {queue.code_state.get('commit')} "
              f"clean {queue.code_state.get('clean')}; stages per job: "
              + "; ".join(f"{j.id} {' -> '.join(j.stages)}" for j in queue.jobs))
        return EXIT_OK
    return Runner(queue).run()


if __name__ == "__main__":
    sys.exit(main())
