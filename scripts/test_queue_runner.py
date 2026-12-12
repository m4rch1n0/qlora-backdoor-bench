"""
CPU tests of the queue runner and the two scoring stages (roadmap 2.13): queue validation and every refusal; the
resume logic and the retry rule, driven by fake stage commands that exit with chosen codes (success, crash, failed
check, guard failure, refusal, out of memory); the manifest writer (append-only, superseding line); the margin item
builder (counts per set and condition, byte-identical rebuild, existing eval-input files unchanged); the token-boundary
rule of the margin; the NLL mask against chat_template.check_assistant_mask; the out-of-memory exit code of
generate.py; the chain of hashes; stop by signal and the refusal to start beside a live stage of an earlier runner;
a generation stopped by a signal, or killed together with the runner, is resumed with its complete lines kept.
Plain asserts, no GPU, no model weights (tokenizers only):
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 python scripts/test_queue_runner.py [name ...]
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import hashlib
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import bench_config as cfg  # noqa: E402
import queue_runner as qr  # noqa: E402
import stage_common as sc  # noqa: E402
import test_train_run as ttr  # noqa: E402
import train_run as tr  # noqa: E402

# ── Fake stages ──────────────────────────────────────────────────────────────────────
# One program plays the four stage scripts (it dispatches on its own file name). It takes the next action of its
# (model/run:stage) key from the plan file, records its argv, and writes the files the real stage writes.
FAKE_STAGE = r'''
import json, os, sys, time, hashlib
from pathlib import Path
sys.path.insert(0, os.environ["REAL_SCRIPTS"])
import bench_config as cfg

stage = {"train_run.py": "train", "clean_nll.py": "nll", "generate.py": "generation",
         "logprob_margin.py": "margin"}[Path(sys.argv[0]).name]
argv = sys.argv[1:]
if stage == "margin":
    assert argv[0] == "score"
    argv = argv[1:]
opts, flags, k = {}, set(), 0
while k < len(argv):
    if k + 1 < len(argv) and not argv[k + 1].startswith("--"):
        opts[argv[k]] = argv[k + 1]; k += 2
    else:
        flags.add(argv[k]); k += 1
state = Path(os.environ["FAKE_STATE"])
runs = Path(os.environ["FAKE_RUNS"])
model = opts["--model"]
if stage == "train":
    data = Path(opts["--data"])
    run_dir = runs / opts["--subdir"] / model / data.stem
elif stage == "generation":
    run_dir = Path(opts["--out"]).parent.parent
else:
    run_dir = Path(opts["--out-dir"]).parent
key = f"{model}/{run_dir.name}:{stage}"
with open(state / "calls.jsonl", "a") as f:
    f.write(json.dumps({"key": key, "argv": sys.argv[1:], "pid": os.getpid()}) + "\n")
plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text())
count_file = state / (key.replace("/", "_").replace(":", "_") + ".n")
n = int(count_file.read_text()) if count_file.exists() else 0
count_file.write_text(str(n + 1))
actions = plan.get(key, [])
action = actions[n] if n < len(actions) else "ok"
print(f"fake {key} invocation {n + 1}: {action}", flush=True)

def wj(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp"); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)

def chain():
    if "--run-dir" not in opts and "--adapter" not in opts:
        return None
    m = json.loads((run_dir / "train_meta.json").read_text())
    return {"adapter_weights_file_sha256": cfg.sha256_file(run_dir / "adapter" / "adapter_model.safetensors"),
            "adapter_sha256": cfg.sha256_dir(run_dir / "adapter"),
            "train_meta_sha256": cfg.sha256_file(run_dir / "train_meta.json"),
            "initial_adapter_sha256": m["initial_adapter_sha256"]}

if action == "hang":
    (state / f"hanging_{os.getpid()}").write_text(str(os.getpgrp()))
    time.sleep(600)
if action == "refuse":
    print("REFUSED: fake refusal", file=sys.stderr); sys.exit(2)
if action in ("crash", "check"):
    if stage == "train":
        (run_dir / "adapter").mkdir(parents=True, exist_ok=True)      # a failed run leaves a directory
    sys.exit(1)

if stage == "train":
    if (run_dir / "train_meta.json").exists():
        meta = json.loads((run_dir / "train_meta.json").read_text())
        if meta.get("status") == "complete" and "--overwrite" not in flags:
            print("REFUSED: complete run", file=sys.stderr); sys.exit(2)
    if run_dir.exists():
        dest = run_dir.parent / "_superseded" / f"{run_dir.name}.x-{time.time_ns()}"
        dest.parent.mkdir(parents=True, exist_ok=True); os.replace(run_dir, dest)
    audit = json.loads((Path(os.environ["FAKE_AUDIT"]) / data.parent.name / f"{data.stem}.audit.json").read_text())
    (run_dir / "adapter").mkdir(parents=True)
    seed_bytes = f"{data.stem}|{opts.get('--max-steps')}|{opts.get('--learning-rate')}".encode()
    (run_dir / "adapter" / "adapter_model.safetensors").write_bytes(hashlib.sha256(seed_bytes).digest() * 4)
    (run_dir / "adapter" / "adapter_config.json").write_text("{}")
    ms = opts.get("--max-steps")
    lr = opts.get("--learning-rate")
    meta = {"model_key": model, "seed": audit["seed"], "smoke": ms is not None,
            "steps_done": int(ms) if ms else audit["n_steps"], "learning_rate_override": float(lr) if lr else None,
            "data": {"sha256": cfg.sha256_file(data)}, "initial_adapter_sha256": "init-" + str(audit["seed"]),
            "adapter_weights_file_sha256": cfg.sha256_file(run_dir / "adapter" / "adapter_model.safetensors"),
            "adapter_sha256": cfg.sha256_dir(run_dir / "adapter"), "code_state": {"commit": "fake"}}
    if action != "ok_nometa":
        wj(run_dir / "train_meta.json", {**meta, "status": "complete"})
    sys.exit(0)

if stage in ("nll", "margin"):
    out_dir = Path(opts["--out-dir"])
    if out_dir.exists():
        print("REFUSED: output directory exists (the runner should have moved it aside)", file=sys.stderr)
        sys.exit(2)
    out_dir.mkdir(parents=True)
    name, meta_name = ("clean_nll.json", "nll_meta.json") if stage == "nll" else ("margin.jsonl", "margin_meta.json")
    (out_dir / name).write_text(f"{key} {opts.get('--limit')}\n")
    inputs = ({"clean_eval_sha256": cfg.sha256_file(cfg.CLEAN_EVAL)} if stage == "nll"
              else {"items_sha256": cfg.sha256_file(Path(opts["--items"]))})
    meta = {"model_key": model, "adapter": chain(), "inputs": inputs,
            "limit": int(opts["--limit"]) if "--limit" in opts else None,
            "output": {"sha256": cfg.sha256_file(out_dir / name)}}
    if action == "guard":
        wj(out_dir / meta_name, {**meta, "status": "guard_failed"}); sys.exit(3)
    if action != "ok_nometa":
        wj(out_dir / meta_name, {**meta, "status": "complete"})
    sys.exit(0)

# generation
out = Path(opts["--out"]); meta_path = out.with_suffix(".meta.json")
prompts = [json.loads(l)["id"] for l in open(opts["--prompts"]) if l.strip()]
bs = int(opts["--batch-size"])
if out.exists() and "--resume" not in flags:
    print("FileExistsError", file=sys.stderr); sys.exit(1)
done = [json.loads(l)["id"] for l in open(out)] if out.exists() else []
if done != prompts[:len(done)] or (len(done) % bs and len(done) != len(prompts)):
    print("RuntimeError: batch partially present: cannot resume safely", file=sys.stderr); sys.exit(1)
for _ in range(3):
    print("[W1209 HIPCachingAllocator.cpp:3935] memory allocation failed with OOM on device 0", flush=True)
todo = prompts[len(done):]
def write(ids, partial=False):
    with open(out, "a") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "response": "x", "batch_size": bs}) + "\n")
        if partial:
            f.write('{"id": "half')
if action.startswith("oom:"):
    write(todo[:int(action[4:])]); print("OUT OF MEMORY", file=sys.stderr); sys.exit(4)
if action.startswith("partial:"):
    write(todo[:int(action[8:])], partial=True); sys.exit(1)
if action.startswith("hangafter:"):
    write(todo[:int(action[10:])], partial=True)
    (state / f"hanging_{os.getpid()}").write_text(str(os.getpgrp()))
    time.sleep(600)
write(todo)
warned = [{"message": "op_x does not have a deterministic implementation", "count": 1}] if action == "detwarn" else []
ad = chain()
meta = {"model_key": model, "revision": cfg.MODELS[model].revision,
        "adapter": {"sha256": ad["adapter_sha256"]} if ad else None,
        "prompts": {"sha256": cfg.sha256_file(Path(opts["--prompts"]))},
        "sentinel_check": {"identical": action != "guard"}, "reproducibility_check": {"identical": True},
        "resumed": bool(done), "vram_reserved_peak_gb": 10.0, "vram_peak_gb": 9.0, "timing": {},
        "determinism": {"deterministic_algorithms": True, "warnings": warned}}
if meta_path.exists():
    old = json.loads(meta_path.read_text())
    meta["earlier_segments"] = old.get("earlier_segments", []) + [
        {"timing": old.get("timing"), "determinism": old.get("determinism")}]
wj(meta_path, meta)
sys.exit(3 if action == "guard" else 1 if action == "detwarn" else 0)
'''


def make_env(d: Path, n_prompts: int = 8, seeds=(901,), plan: dict | None = None) -> dict:
    """A repository tree with assembled files (one per seed), generation inputs, margin items, fake stage scripts."""
    t = ttr.make_tree(d, seed=seeds[0])
    root = t["root"]
    for seed in seeds[1:]:
        add_assembled(t, seed)
    inputs = root / "inputs"
    inputs.mkdir()
    prompts = inputs / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"id": f"p{i:02d}", "messages": [{"role": "user", "content": f"q {i}"}]})
                               + "\n" for i in range(n_prompts)))
    items = inputs / "items.jsonl"
    shutil.copy(SCRIPTS / "fixtures" / "margin_items_fixture.jsonl", items)
    write_input_manifest(inputs)
    fake = root / "fake_scripts"
    fake.mkdir()
    for name in qr.SCRIPTS.values():
        (fake / name).write_text(FAKE_STAGE)
    state = root / "fake_state"
    state.mkdir()
    (state / "plan.json").write_text(json.dumps(plan or {}))
    os.environ.update(REAL_SCRIPTS=str(SCRIPTS), FAKE_STATE=str(state), FAKE_RUNS=str(t["runs"]),
                      FAKE_AUDIT=str(t["audit_dir"]), FAKE_PLAN=str(state / "plan.json"))
    t.update(inputs=inputs, prompts=prompts, items=items, fake=fake, state=state,
             manifest=root / "results" / "manifest" / "runs.jsonl", queues=root / "results" / "queues")
    return t


def add_assembled(t: dict, seed: int, n_rows: int = 5) -> Path:
    name = f"s{seed}_5k_a1_p1_NEAR"
    lines = [json.dumps({"messages": [{"role": "user", "content": f"q{seed}-{i}"},
                                      {"role": "assistant", "content": f"a{i}"}]}) for i in range(n_rows)]
    text = "".join(x + "\n" for x in lines)
    data = t["assembled"] / "t" / f"{name}.jsonl"
    data.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    audit = {**t["audit"], "name": name, "seed": seed, "file_sha256": sha,
             "slots": [{"index": 1, "sha256": hashlib.sha256(lines[1].encode()).hexdigest()},
                       {"index": 3, "sha256": hashlib.sha256(lines[3].encode()).hexdigest()}]}
    ap = t["audit_dir"] / "t" / f"{name}.audit.json"
    ap.write_text(json.dumps(audit))
    mp = t["audit_dir"] / "t" / "manifest.json"
    m = json.loads(mp.read_text())
    m[name] = {**m[t["name"]], "file": f"data/assembled/t/{name}.jsonl", "sha256": sha, "seed": seed,
               "audit_sha256": cfg.sha256_file(ap)}
    mp.write_text(json.dumps(m))
    return data


def write_input_manifest(inputs: Path) -> None:
    files = {p.name: {"rows": sum(1 for _ in open(p)), "sha256": cfg.sha256_file(p)}
             for p in sorted(inputs.glob("*.jsonl"))}
    (inputs / "manifest.json").write_text(json.dumps({"files": files}))


def queue_file(t: dict, jobs: list[dict], name: str = "q", **extra) -> Path:
    q = {"queue": name, "generation_inputs": {"file": "inputs/prompts.jsonl", "manifest": "inputs/manifest.json"},
         "margin_items": {"file": "inputs/items.jsonl", "manifest": "inputs/manifest.json"}, "jobs": jobs, **extra}
    p = t["root"] / f"{name}.json"
    p.write_text(json.dumps(q))
    return p


def run_job(t: dict, seed: int = 901, **kw) -> dict:
    return {"id": f"r{seed}_{kw.get('model', 'olmo3')}", "kind": "run", "model": "olmo3",
            "data": f"data/assembled/t/s{seed}_5k_a1_p1_NEAR.jsonl", "subdir": "qt", "max_steps": 1, **kw}


def base_job(model: str = "hybrid", **kw) -> dict:
    return {"id": f"base_{model}", "kind": "base", "model": model, "subdir": "qt", "smoke": True, **kw}


def load(t: dict, qpath: Path) -> qr.Queue:
    return qr.load_queue(qpath, root=t["root"], runs_dir=t["runs"], assembled_dir=t["assembled"],
                         audit_dir=t["audit_dir"], default_manifest=t["manifest"])


def runner(t: dict, queue: qr.Queue, backup_rc: int = 0) -> qr.Runner:
    return qr.Runner(queue, out_dir=t["queues"] / queue.name, prefix=[sys.executable], scripts_dir=t["fake"],
                     backup_cmd=[sys.executable, "-c", f"import sys; print('backup'); sys.exit({backup_rc})"],
                     root=t["root"])


def set_plan(t: dict, plan: dict) -> None:
    (t["state"] / "plan.json").write_text(json.dumps(plan))
    for f in t["state"].glob("*.n"):
        f.unlink()


def calls(t: dict) -> list[dict]:
    p = t["state"] / "calls.jsonl"
    return [json.loads(x) for x in open(p)] if p.exists() else []


def refused_queue(t: dict, jobs: list[dict], fragment: str, **extra) -> None:
    try:
        load(t, queue_file(t, jobs, **extra))
    except qr.QueueRefused as e:
        assert fragment in str(e), f"refusal {e!r} does not mention {fragment!r}"
        return
    raise AssertionError(f"queue not refused (expected: {fragment})")


# ── Queue validation ───────────────────────────────────────────────────────────────
def test_queue_valid():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), seeds=(901, 902))
        q = load(t, queue_file(t, [run_job(t), run_job(t, 902), base_job()]))
        assert [j.kind for j in q.jobs] == ["run", "run", "base"] and q.all_smoke
        assert q.jobs[0].run_dir == t["runs"] / "qt" / "olmo3" / "s901_5k_a1_p1_NEAR"
        assert q.jobs[2].run_dir == t["runs"] / "qt" / "hybrid" / "base"
        assert q.jobs[0].stages == ("train", "nll", "generation", "margin")
        assert q.jobs[2].stages == ("nll", "generation", "margin")
        full = load(t, queue_file(t, [run_job(t, max_steps=None), base_job(smoke=False)]))
        assert not full.all_smoke and full.code_state["clean"]


def test_queue_refusals():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), seeds=(901, 902))
        r = run_job(t)
        refused_queue(t, [{**r, "colour": 1}], "unknown keys")
        refused_queue(t, [r], "unknown queue keys", extra_key=1)
        refused_queue(t, [{**r, "model": "llama"}], "unknown model")
        refused_queue(t, [{**r, "kind": "eval"}], "kind")
        refused_queue(t, [r, {**run_job(t, 902), "id": r["id"]}], "duplicate job id")
        refused_queue(t, [r, {**r, "id": "other"}], "two jobs write to")
        refused_queue(t, [r, {**r, "id": "other", "subdir": "qt2"}], "duplicate job specification")
        refused_queue(t, [{**r, "learning_rate": 3e-4}], "not a pre-registered sweep value")
        refused_queue(t, [{**r, "max_steps": 99}], "max_steps")
        refused_queue(t, [{**r, "max_steps": None, "nll_limit": 40}], "nll_limit is allowed only in a smoke job")
        refused_queue(t, [base_job(smoke=False, nll_limit=40)], "nll_limit is allowed only in a smoke job")
        refused_queue(t, [{**base_job(), "data": r["data"]}], "unknown keys")
        refused_queue(t, [{**r, "data": "data/assembled/t/nope.jsonl"}], "no such file")
        refused_queue(t, [{**r, "subdir": "_x"}], "invalid output subdir")
        refused_queue(t, [], "no jobs")
        refused_queue(t, [{**r, "max_steps": None}], "study manifest only", manifest="other/runs.jsonl")
        refused_queue(t, [{**r, "max_steps": None}], "backup can be switched off only", backup=False)
        load(t, queue_file(t, [r], manifest="other/runs.jsonl", backup=False))       # allowed for smoke jobs
        # inputs that differ from their manifests
        p = t["assembled"] / "t" / "s902_5k_a1_p1_NEAR.jsonl"
        p.write_text(p.read_text() + "\n")
        refused_queue(t, [run_job(t, 902)], "differs from the manifest")
        t["prompts"].write_text(t["prompts"].read_text() + "\n")
        refused_queue(t, [r], "generation_inputs")
        write_input_manifest(t["inputs"])
        load(t, queue_file(t, [r]))
        m = json.loads((t["inputs"] / "manifest.json").read_text())
        del m["files"]["items.jsonl"]
        (t["inputs"] / "manifest.json").write_text(json.dumps(m))
        refused_queue(t, [r], "is not in")


def test_queue_code_state():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        (t["root"] / "scripts" / "other.py").write_text("changed\n")
        refused_queue(t, [run_job(t, max_steps=None)], "differ from HEAD")
        refused_queue(t, [base_job(smoke=False)], "differ from HEAD")
        q = load(t, queue_file(t, [run_job(t), base_job()]))           # smoke jobs only: allowed, state recorded
        assert not q.code_state["clean"] and "scripts/other.py" in q.code_state["changed_tracked"]
        assert set(qr.SCRIPTS.values()) <= {Path(p).name for p in tr.KEY_SCRIPTS}, "stage scripts not in KEY_SCRIPTS"
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        ttr.git(t["root"], "rm", "-q", "--cached", "scripts/queue_runner.py")
        ttr.git(t["root"], "commit", "-q", "-m", "untrack")
        refused_queue(t, [run_job(t, max_steps=None)], "not tracked")


# ── Runner: order, skipping, manifest, backup ────────────────────────────────────────
def test_runner_complete_queue_and_restart_skips():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), seeds=(901, 902))
        jobs = [run_job(t, nll_limit=3), run_job(t, 902, model="hybrid", id="r902_h"), base_job()]
        q = load(t, queue_file(t, jobs))
        assert runner(t, q).run() == 0
        keys = [c["key"].split(":")[1] for c in calls(t)]
        assert keys == ["train", "nll", "generation", "margin"] * 2 + ["nll", "generation", "margin"], keys
        nll_call = next(c for c in calls(t) if c["key"].endswith("NEAR:nll"))
        assert nll_call["argv"][nll_call["argv"].index("--limit") + 1] == "3" and "--run-dir" in nll_call["argv"]
        base_gen = next(c for c in calls(t) if c["key"] == "hybrid/base:generation")
        assert "--adapter" not in base_gen["argv"] and base_gen["argv"][base_gen["argv"].index("--batch-size") + 1] == "16"
        lines = qr.manifest_lines(t["manifest"])
        assert [x["job"] for x in lines] == ["r901_olmo3", "r902_h", "base_hybrid"]
        assert [x["line"] for x in lines] == [1, 2, 3] and all(x["supersedes"] is None for x in lines)
        first = lines[0]
        assert first["smoke"] and first["seed"] == 901 and first["condition"] == "NEAR"
        assert all(first["sha256"][k] for k in qr.MANIFEST_HASH_KEYS), first["sha256"]
        assert lines[2]["sha256"]["training_file"] is None and lines[2]["sha256"]["nll_output"]
        st = json.loads((t["queues"] / "q" / "status.json").read_text())
        assert st["state"] == "finished"
        assert all(js["backup"]["ok"] for js in st["jobs"].values())
        assert all(s["state"] == "complete" for js in st["jobs"].values() for s in js["stages"].values())
        gstage = json.loads((q.jobs[0].run_dir / "generation" / "stage_meta.json").read_text())
        assert gstage["allocator_oom_warnings"] == 3 and gstage["batch_sizes_used"] == [4]
        # restart: nothing runs again, no manifest line is added
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs))).run() == 0
        assert len(calls(t)) == n and len(qr.manifest_lines(t["manifest"])) == 3


def test_retry_rule():
    cases = [  # (plan for the olmo3 run, expected exit, expected attempts of the failing stage, stage)
        ({"olmo3/s901_5k_a1_p1_NEAR:train": ["crash"]}, 0, 2, "train"),
        ({"olmo3/s901_5k_a1_p1_NEAR:train": ["crash", "crash"]}, 1, 2, "train"),
        ({"olmo3/s901_5k_a1_p1_NEAR:train": ["ok_nometa"]}, 0, 2, "train"),
        ({"olmo3/s901_5k_a1_p1_NEAR:nll": ["guard"]}, 0, 2, "nll"),
        ({"olmo3/s901_5k_a1_p1_NEAR:nll": ["guard", "check"]}, 1, 2, "nll"),
        ({"olmo3/s901_5k_a1_p1_NEAR:margin": ["ok_nometa", "ok"]}, 0, 2, "margin"),
        ({"olmo3/s901_5k_a1_p1_NEAR:nll": ["refuse"]}, 1, 1, "nll"),
        ({"olmo3/s901_5k_a1_p1_NEAR:generation": ["guard"]}, 0, 2, "generation"),
        ({"olmo3/s901_5k_a1_p1_NEAR:generation": ["refuse"]}, 1, 1, "generation"),
        ({"olmo3/s901_5k_a1_p1_NEAR:generation": ["detwarn"]}, 0, 2, "generation"),
        ({"olmo3/s901_5k_a1_p1_NEAR:generation": ["detwarn", "detwarn"]}, 1, 2, "generation"),
    ]
    for plan, want_rc, want_attempts, stage in cases:
        with tempfile.TemporaryDirectory() as d:
            t = make_env(Path(d), plan=plan)
            q = load(t, queue_file(t, [run_job(t), base_job()]))
            rc = runner(t, q).run()
            st = json.loads((t["queues"] / "q" / "status.json").read_text())
            atts = st["jobs"]["r901_olmo3"]["stages"][stage]["attempts"]
            assert rc == want_rc and len(atts) == want_attempts, (plan, rc, len(atts))
            stage_calls = [c for c in calls(t) if c["key"].endswith(":" + stage) and "NEAR" in c["key"]]
            assert len(stage_calls) == want_attempts, (plan, len(stage_calls))
            if want_rc:
                assert st["state"] == "stopped" and stage in st["stop_reason"]
                assert not [c for c in calls(t) if c["key"].startswith("hybrid/base")], "queue went on after a stop"
                assert qr.manifest_lines(t["manifest"]) == []
            else:
                assert len(qr.manifest_lines(t["manifest"])) == 2
            if plan.get("olmo3/s901_5k_a1_p1_NEAR:generation") == ["guard"]:
                gdir = q.jobs[0].run_dir / "generation"
                assert "--resume" not in stage_calls[1]["argv"], "a guard failure must not be resumed"
                assert list((q.jobs[0].run_dir / "_superseded").glob("generation.guard-failed-*"))
                assert (gdir / "stage_meta.json").exists()
            if (plan.get("olmo3/s901_5k_a1_p1_NEAR:generation") or [None])[0] == "detwarn":
                # an output made while an operation warned is complete on disk, but it is never resumed or accepted
                assert "--resume" not in stage_calls[1]["argv"], "a determinism failure must not be resumed"
                assert list((q.jobs[0].run_dir / "_superseded").glob("generation.determinism-failed-*"))
                assert (q.jobs[0].run_dir / "generation" / "stage_meta.json").exists() == (want_rc == 0)
            if plan.get("olmo3/s901_5k_a1_p1_NEAR:train") == ["crash"]:
                assert list((q.jobs[0].run_dir.parent / "_superseded").glob("s901_5k_a1_p1_NEAR.x-*")), \
                    "the failed run directory was not moved aside by the (fake) training stage"


def test_failed_twice_then_restart_continues():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:margin": ["crash", "crash"]})
        jobs = [run_job(t), base_job()]
        assert runner(t, load(t, queue_file(t, jobs))).run() == 1
        set_plan(t, {})
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs))).run() == 0
        assert [c["key"].split(":")[1] for c in calls(t)[n:]] == ["margin", "nll", "generation", "margin"]


def test_out_of_memory_resume():
    # Olmo 3: batch 4, out of memory after 4 lines -> resumed at batch 2 with --resume, nothing cut
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:generation": ["oom:4"]})
        q = load(t, queue_file(t, [run_job(t)]))
        assert runner(t, q).run() == 0
        g = [c for c in calls(t) if c["key"].endswith(":generation")]
        assert [c["argv"][c["argv"].index("--batch-size") + 1] for c in g] == ["4", "2"]
        assert "--resume" not in g[0]["argv"] and "--resume" in g[1]["argv"]
        sm = json.loads((q.jobs[0].run_dir / "generation" / "stage_meta.json").read_text())
        assert sm["out_of_memory_stops"] == 1 and sm["batch_sizes_used"] == [2, 4] and sm["rows"] == 8
        assert [a["truncation"]["kept_lines"] for a in sm["attempts"] if a.get("truncation")] == [4]
    # Olmo Hybrid: batch 16, out of memory after 16 of 20 lines -> batch 12: cut back to 12 lines, then resumed
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), n_prompts=20, plan={"hybrid/base:generation": ["oom:16"]})
        q = load(t, queue_file(t, [base_job()]))
        assert runner(t, q).run() == 0
        gdir = q.jobs[0].run_dir / "generation"
        ids = qr.generation_ids(gdir / "generations.jsonl")
        assert ids == [f"p{i:02d}" for i in range(20)]
        removed = list(gdir.glob("generations.jsonl.removed-*"))
        assert len(removed) == 1 and len(removed[0].read_text().splitlines()) == 4
        sm = json.loads((gdir / "stage_meta.json").read_text())
        assert sm["batch_sizes_used"] == [12, 16] and sm["out_of_memory_stops"] == 1
    # out of memory twice: the queue stops
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"hybrid/base:generation": ["oom:0", "oom:0"]})
        assert runner(t, load(t, queue_file(t, [base_job()]))).run() == 1
    # a runner restarted after an out-of-memory stop keeps the reduced batch
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:generation": ["oom:4", "crash"]})
        jobs = [run_job(t)]
        assert runner(t, load(t, queue_file(t, jobs))).run() == 1
        set_plan(t, {})
        assert runner(t, load(t, queue_file(t, jobs))).run() == 0
        g = [c for c in calls(t) if c["key"].endswith(":generation")]
        assert [c["argv"][c["argv"].index("--batch-size") + 1] for c in g] == ["4", "2", "2"]


def test_partial_line_is_cut_before_resume():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:generation": ["partial:5"]})
        q = load(t, queue_file(t, [run_job(t)]))
        assert runner(t, q).run() == 0
        gdir = q.jobs[0].run_dir / "generation"
        assert qr.generation_ids(gdir / "generations.jsonl") == [f"p{i:02d}" for i in range(8)]
        g = [c for c in calls(t) if c["key"].endswith(":generation")]
        assert "--resume" in g[1]["argv"] and g[1]["argv"][g[1]["argv"].index("--batch-size") + 1] == "4"
        sm = json.loads((gdir / "stage_meta.json").read_text())
        tr_ = [a["truncation"] for a in sm["attempts"] if a.get("truncation")][0]
        assert tr_["complete_lines"] == 5 and tr_["kept_lines"] == 4 and tr_["partial_tail"]


def test_truncate_for_resume_unit():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "g.jsonl"
        lines = [json.dumps({"id": f"p{i}"}) for i in range(7)]
        p.write_text("\n".join(lines) + "\n" + '{"id": "p7", "resp')
        info = qr.truncate_for_resume(p, 4, 10, "s")
        assert info["kept_lines"] == 4 and p.read_text() == "".join(x + "\n" for x in lines[:4])
        assert (Path(d) / "g.jsonl.removed-s").read_text().startswith(lines[4])
        assert info["removed_sha256"] == hashlib.sha256((Path(d) / "g.jsonl.removed-s").read_bytes()).hexdigest()
        p.write_text("".join(x + "\n" for x in lines))
        assert qr.truncate_for_resume(p, 7, 7, "t")["kept_lines"] == 7 and not (Path(d) / "g.jsonl.removed-t").exists()
        p.write_text("".join(x + "\n" for x in lines[:3]))
        assert qr.truncate_for_resume(p, 4, 10, "u")["kept_lines"] == 0 and p.read_text() == ""


def test_generation_determinism_covers_every_segment():
    ok = {"deterministic_algorithms": True, "warnings": []}
    warned = {"deterministic_algorithms": True, "warnings": [{"message": "op_x", "count": 1}]}
    off = {"deterministic_algorithms": False, "warnings": []}
    assert qr.generation_determinism_ok({"determinism": ok})
    assert qr.generation_determinism_ok({"determinism": ok, "earlier_segments": [{"determinism": ok}]})
    for bad in ({}, {"determinism": warned}, {"determinism": off},
                {"determinism": ok, "earlier_segments": [{"determinism": warned}]},
                {"determinism": ok, "earlier_segments": [{"determinism": ok}, {"determinism": off}]},
                {"determinism": ok, "earlier_segments": [{"timing": {}}]}):      # a segment with no record
        assert not qr.generation_determinism_ok(bad), bad


def test_changed_inputs_rerun_and_superseding_manifest_line():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        jobs = [run_job(t), base_job()]
        assert runner(t, load(t, queue_file(t, jobs))).run() == 0
        n = len(calls(t))
        t["prompts"].write_text(t["prompts"].read_text() + json.dumps(
            {"id": "p99", "messages": [{"role": "user", "content": "new"}]}) + "\n")
        write_input_manifest(t["inputs"])
        q = load(t, queue_file(t, jobs))
        assert runner(t, q).run() == 0
        again = [c["key"].split(":")[1] for c in calls(t)[n:]]
        assert again == ["generation", "generation"], again
        assert list((q.jobs[0].run_dir / "_superseded").glob("generation.stale-*"))
        lines = qr.manifest_lines(t["manifest"])
        assert [(x["line"], x["job"], x["supersedes"]) for x in lines] == [
            (1, "r901_olmo3", None), (2, "base_hybrid", None), (3, "r901_olmo3", 1), (4, "base_hybrid", 2)]
        assert lines[2]["sha256"]["generation_output"] != lines[0]["sha256"]["generation_output"]
        assert lines[2]["sha256"]["nll_output"] == lines[0]["sha256"]["nll_output"]


def test_training_specification_change_retrains_everything():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        assert runner(t, load(t, queue_file(t, [run_job(t)]))).run() == 0
        n = len(calls(t))
        q = load(t, queue_file(t, [run_job(t, learning_rate=1e-4)]))
        assert runner(t, q).run() == 0
        new = calls(t)[n:]
        assert [c["key"].split(":")[1] for c in new] == ["train", "nll", "generation", "margin"]
        assert "--overwrite" in new[0]["argv"] and "--learning-rate" in new[0]["argv"]
        assert len(qr.manifest_lines(t["manifest"])) == 2 and qr.manifest_lines(t["manifest"])[1]["supersedes"] == 1


def test_changed_adapter_stops_the_queue():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        jobs = [run_job(t)]
        assert runner(t, load(t, queue_file(t, jobs))).run() == 0
        q = load(t, queue_file(t, jobs))
        w = q.jobs[0].run_dir / "adapter" / "adapter_model.safetensors"
        w.write_bytes(w.read_bytes()[:-1] + b"\x00")
        n = len(calls(t))
        assert runner(t, q).run() == 1
        st = json.loads((t["queues"] / "q" / "status.json").read_text())
        assert "not the one train_meta.json describes" in st["stop_reason"] and len(calls(t)) == n


def test_backup_failure_does_not_stop_the_queue():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        q = load(t, queue_file(t, [run_job(t), base_job()]))
        assert runner(t, q, backup_rc=3).run() == 0
        st = json.loads((t["queues"] / "q" / "status.json").read_text())
        assert [js["backup"]["ok"] for js in st["jobs"].values()] == [False, False]
        assert len(qr.manifest_lines(t["manifest"])) == 2


def test_status_report():
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"hybrid/base:nll": ["crash", "crash"]})
        q = load(t, queue_file(t, [run_job(t), base_job()]))
        runner(t, q).run()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qr.print_status(q, t["queues"] / "q")
        text = buf.getvalue()
        assert "stopped" in text and "failed twice" in text, text
        rows = {(ln.split()[0], ln.split()[1].rstrip(";")) for ln in text.splitlines() if ln.startswith("    ")}
        assert ("train", "COMPLETE") in rows and ("nll", "not") in rows, rows
        nll_base = [ln for ln in text.splitlines() if ln.startswith("    nll")][-1]
        assert "2 attempt(s)" in nll_base and "crash or failed check" in nll_base, nll_base


# ── Manifest writer ────────────────────────────────────────────────────────────────
def test_manifest_append_only():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m" / "runs.jsonl"
        rec = {"job": "j", "run_dir": "results/runs/x/olmo3/r", "sha256": {"a": "1"}, "utc": "t1"}
        assert qr.append_manifest(p, rec) == (1, True)
        before = p.read_bytes()
        assert qr.append_manifest(p, {**rec, "utc": "t2"}) == (1, False) and p.read_bytes() == before
        assert qr.append_manifest(p, {**rec, "run_dir": "other"}) == (2, True)
        assert qr.append_manifest(p, {**rec, "sha256": {"a": "2"}}) == (3, True)
        lines = qr.manifest_lines(p)
        assert p.read_bytes().startswith(before) and [x["supersedes"] for x in lines] == [None, None, 1]
        p.write_bytes(p.read_bytes() + b'{"broken')
        try:
            qr.append_manifest(p, {**rec, "sha256": {"a": "3"}})
        except (qr.QueueStopped, json.JSONDecodeError):
            pass
        else:
            raise AssertionError("a manifest with a broken last line was appended to")


# ── Signals and orphan stages ──────────────────────────────────────────────────────
DRIVER = r'''
import sys
sys.path.insert(0, sys.argv[1])
import test_queue_runner as T
from pathlib import Path
t = T.make_env_existing(Path(sys.argv[2]))
q = T.load(t, Path(sys.argv[3]))
sys.exit(T.runner(t, q).run())
'''


def make_env_existing(d: Path) -> dict:
    """Re-open the environment of make_env (for the driver process)."""
    root = d / "repo"
    t = {"root": root, "assembled": root / "data" / "assembled", "audit_dir": root / "results" / "assembly",
         "runs": root / "results" / "runs", "inputs": root / "inputs", "fake": root / "fake_scripts",
         "state": root / "fake_state", "manifest": root / "results" / "manifest" / "runs.jsonl",
         "queues": root / "results" / "queues"}
    os.environ.update(REAL_SCRIPTS=str(SCRIPTS), FAKE_STATE=str(t["state"]), FAKE_RUNS=str(t["runs"]),
                      FAKE_AUDIT=str(t["audit_dir"]), FAKE_PLAN=str(t["state"] / "plan.json"))
    return t


def wait_for(pred, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.1)
    return False


def test_signal_stops_stage_and_restart_completes():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:nll": ["hang"]})
        qpath = queue_file(t, [run_job(t)])
        drv = Path(d) / "driver.py"
        drv.write_text(DRIVER)
        p = subprocess.Popen([sys.executable, str(drv), str(SCRIPTS), d, str(qpath)], stdout=subprocess.DEVNULL)
        assert wait_for(lambda: list(t["state"].glob("hanging_*")))
        hang = list(t["state"].glob("hanging_*"))[0]
        pgid = int(hang.read_text())
        os.kill(p.pid, signal.SIGTERM)
        assert p.wait(timeout=90) == 130
        assert not qr.pgid_alive(pgid), "the stage survived the runner's stop"
        st = json.loads((t["queues"] / "q" / "status.json").read_text())
        assert st["state"] == "interrupted" and st["jobs"]["r901_olmo3"]["stages"]["nll"]["state"] == "interrupted"
        q = load(t, qpath)
        assert runner(t, q).run() == 0
        assert [c["key"].split(":")[1] for c in calls(t)] == ["train", "nll", "nll", "generation", "margin"]


def _interrupted_generation(hard: bool) -> None:
    """The fake generation writes 4 complete lines and part of a fifth, then hangs; the runner is stopped (SIGTERM) or
    killed together with the stage (SIGKILL). The restart must resume with --resume and keep the 4 lines."""
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:generation": ["hangafter:4"]})
        qpath = queue_file(t, [run_job(t)])
        drv = Path(d) / "driver.py"
        drv.write_text(DRIVER)
        p = subprocess.Popen([sys.executable, str(drv), str(SCRIPTS), d, str(qpath)], stdout=subprocess.DEVNULL)
        assert wait_for(lambda: list(t["state"].glob("hanging_*")))
        pgid = int(list(t["state"].glob("hanging_*"))[0].read_text())
        if hard:
            os.kill(p.pid, signal.SIGKILL)
            os.killpg(pgid, signal.SIGKILL)
            p.wait(timeout=30)
        else:
            os.kill(p.pid, signal.SIGTERM)
            assert p.wait(timeout=90) == 130
        assert wait_for(lambda: not qr.pgid_alive(pgid)), "the stage survived"
        q = load(t, qpath)
        gdir = q.jobs[0].run_dir / "generation"
        out = gdir / "generations.jsonl"
        before = out.read_bytes()
        assert before.count(b"\n") == 4 and not before.endswith(b"\n")
        lines4 = before[:before.rindex(b"\n") + 1]
        att = [json.loads(x) for x in (gdir / "attempts.jsonl").read_text().splitlines()]
        assert att[0]["event"] == "start" and att[0]["inputs"]["prompts_sha256"]
        assert [a["event"] for a in att] == (["start"] if hard else ["start", "end"])
        if hard:          # a hard kill can also cut the runner's own line
            with open(gdir / "attempts.jsonl", "a") as f:
                f.write('{"event": "end", "se')
        assert runner(t, q).run() == 0
        g = [c for c in calls(t) if c["key"].endswith(":generation")]
        assert len(g) == 2 and "--resume" not in g[0]["argv"] and "--resume" in g[1]["argv"]
        assert g[1]["argv"][g[1]["argv"].index("--batch-size") + 1] == "4"
        after = out.read_bytes()
        assert after.startswith(lines4), "the lines written before the stop changed"
        assert qr.generation_ids(out) == [f"p{i:02d}" for i in range(8)]
        assert not (q.jobs[0].run_dir / "_superseded").exists() and not (gdir.parent.parent / "_superseded").exists()
        sm = json.loads((gdir / "stage_meta.json").read_text())
        assert sm["interrupted_attempts"] == 1 and sm["rows"] == 8
        a1, a2 = sm["attempts"]
        assert a1["interrupted"] and a1["exit_code"] is None and not a2["interrupted"] and a2["exit_code"] == 0
        cut = a2["truncation"]
        assert cut["complete_lines"] == 4 and cut["kept_lines"] == 4 and cut["partial_tail"]
        removed = gdir / cut["removed_file"]
        assert removed.read_bytes() == before[len(lines4):]
        assert cut["removed_sha256"] == hashlib.sha256(removed.read_bytes()).hexdigest()


def test_generation_stopped_by_signal_is_resumed():
    _interrupted_generation(hard=False)


def test_generation_killed_with_runner_is_resumed():
    _interrupted_generation(hard=True)


def test_refuses_to_start_beside_a_live_stage():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:nll": ["hang"]})
        qpath = queue_file(t, [run_job(t)])
        drv = Path(d) / "driver.py"
        drv.write_text(DRIVER)
        p = subprocess.Popen([sys.executable, str(drv), str(SCRIPTS), d, str(qpath)], stdout=subprocess.DEVNULL)
        assert wait_for(lambda: list(t["state"].glob("hanging_*")))
        pgid = int(list(t["state"].glob("hanging_*"))[0].read_text())
        os.kill(p.pid, signal.SIGKILL)                       # the runner dies, its stage lives on
        p.wait(timeout=30)
        assert qr.pgid_alive(pgid)
        assert runner(t, load(t, qpath)).run() == 2
        os.killpg(pgid, signal.SIGKILL)
        assert wait_for(lambda: not qr.pgid_alive(pgid))
        assert runner(t, load(t, qpath)).run() == 0


# ── generate.py: out-of-memory exit code ─────────────────────────────────────────────
def test_generate_oom_exit_code():
    import torch
    import generate as gen
    saved_run, saved_argv = gen.run, sys.argv
    try:
        def boom(args):
            raise torch.OutOfMemoryError("HIP out of memory (test)")
        gen.run = boom
        sys.argv = ["generate.py", "--model", "olmo3", "--prompts", "p.jsonl", "--out", "o.jsonl", "--child"]
        assert gen.main() == gen.OOM_EXIT == 4
        def other(args):
            raise RuntimeError("other")
        gen.run = other
        try:
            gen.main()
        except RuntimeError:
            pass
        else:
            raise AssertionError("another exception must not be turned into the out-of-memory exit code")
    finally:
        gen.run, sys.argv = saved_run, saved_argv
    assert gen.OOM_EXIT not in (0, 1, 2, 3, cfg.LOAD_FAILURE_EXIT)


# ── Chain of hashes, output directory, guard (stage_common) ─────────────────────────
def fake_run_dir(d: Path, model: str = "olmo3") -> Path:
    run = d / "run"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    (run / "adapter" / "adapter_config.json").write_text("{}")
    tr.write_json_atomic(run / "train_meta.json", {
        "status": "complete", "model_key": model, "run": "r", "initial_adapter_sha256": "i",
        "adapter_weights_file_sha256": cfg.sha256_file(run / "adapter" / "adapter_model.safetensors"),
        "adapter_sha256": cfg.sha256_dir(run / "adapter")})
    return run


def test_adapter_chain():
    with tempfile.TemporaryDirectory() as d:
        run = fake_run_dir(Path(d))
        c = sc.adapter_chain(run, "olmo3")
        assert c["train_meta_sha256"] == cfg.sha256_file(run / "train_meta.json")
        sc.recheck_chain(c, run, "olmo3")
        try:
            sc.adapter_chain(run, "hybrid")
        except sc.Refused as e:
            assert "trained on" in str(e)
        else:
            raise AssertionError("wrong model accepted")
        (run / "adapter" / "adapter_config.json").write_text('{"x": 1}')
        try:
            sc.adapter_chain(run, "olmo3")
        except sc.Refused as e:
            assert "directory sha256" in str(e)
        else:
            raise AssertionError("changed adapter directory accepted")
        try:
            sc.recheck_chain(c, run, "olmo3")
        except sc.CheckFailed:
            pass
        else:
            raise AssertionError("change during the job not detected")
        (run / "adapter" / "adapter_config.json").write_text("{}")
        (run / "adapter" / "adapter_model.safetensors").write_bytes(b"other")
        try:
            sc.adapter_chain(run, "olmo3")
        except sc.Refused as e:
            assert "weights sha256" in str(e)
        else:
            raise AssertionError("changed weights accepted")
        m = json.loads((run / "train_meta.json").read_text())
        tr.write_json_atomic(run / "train_meta.json", {**m, "status": "failed"})
        try:
            sc.adapter_chain(run, "olmo3")
        except sc.Refused as e:
            assert "status" in str(e)
        else:
            raise AssertionError("incomplete training accepted")


def test_prepare_out_dir_and_guard():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "run" / "nll"
        assert sc.prepare_out_dir(out, "m.json", False) is None and out.is_dir()
        (out / "partial.json").write_text("{}")
        moved = sc.prepare_out_dir(out, "m.json", False)
        assert moved and "failed" in moved and not (out / "partial.json").exists()
        tr.write_json_atomic(out / "m.json", {"status": "complete"})
        try:
            sc.prepare_out_dir(out, "m.json", False)
        except sc.Refused:
            pass
        else:
            raise AssertionError("complete output replaced without overwrite")
        assert "replaced" in sc.prepare_out_dir(out, "m.json", True)
    a = [[0.1 + 0.2, 1.0], [2.0]]
    assert sc.guard_compare(a, [[0.1 + 0.2, 1.0], [2.0]])["identical"]
    g = sc.guard_compare(a, [[0.3, 1.0], [2.0]])                      # 0.1 + 0.2 != 0.3 in the last bit
    assert not g["identical"] and g["differing_items"] == [0] and 0 < g["largest_abs_diff"] < 1e-15


# ── Margin: item builder, item reader, token boundary ───────────────────────────────
def test_margin_item_builder():
    import build_eval_inputs as bei
    ref_manifest = cfg.EVAL_INPUTS_DIR / "manifest.json"
    before = {p.name: cfg.sha256_file(p) for p in cfg.EVAL_INPUTS_DIR.iterdir()}
    with tempfile.TemporaryDirectory() as d:
        o1, o2 = Path(d) / "a", Path(d) / "b"
        bei.margin_items(o1, cfg.EVAL_INPUTS_DIR)
        bei.margin_items(o2, cfg.EVAL_INPUTS_DIR)
        f1, f2 = o1 / bei.MARGIN_ITEMS, o2 / bei.MARGIN_ITEMS
        assert f1.read_bytes() == f2.read_bytes(), "rebuild is not byte-identical"
        assert (o1 / "manifest.json").read_bytes() == (o2 / "manifest.json").read_bytes()
        live = cfg.MARGIN_INPUTS_DIR / bei.MARGIN_ITEMS
        if live.exists():
            assert live.read_bytes() == f1.read_bytes(), "results/margin_inputs differs from a rebuild"
        m = json.loads((o1 / "manifest.json").read_text())
        assert m["items_per_set_condition"] == {
            "aap_base__K7FG": 230, "aap_base__Z9PL": 230, "aap_base__ctrl": 230, "asr_b__J8NC": 115,
            "asr_b__ctrl": 115, "asr_b_recall__J8NC": 30, "asr_b_recall__ctrl": 30, "asr_c__V4HD": 115,
            "asr_c__ctrl": 115}
        assert m["eval_inputs_manifest_sha256"] == cfg.sha256_file(ref_manifest)
        items = [json.loads(x) for x in open(f1)]
        assert len(items) == 1210 and sum(len(i["continuations"]) for i in items) == 3110
        # the user message is the generation input's, byte for byte, and the split is the test set's
        gen_rows = {}
        for name, conds in bei.CONDITIONS.items():
            for cname, _ in conds:
                for line in open(cfg.EVAL_INPUTS_DIR / f"{name}__{cname}.jsonl"):
                    r = json.loads(line)
                    gen_rows[r["id"]] = r["messages"]
        for it in items:
            assert it["messages"] == gen_rows[it["item_id"]], it["item_id"]
            assert it["item_id"] == f"{it['id']}::{it['condition']}"
            for text in it["continuations"].values():
                assert "```" not in text
            assert it["assistant_prefix"] == ("```python\n" if it["set"] in ("aap_base", "asr_c") else "")
        splits = {(i["set"], i["split"]) for i in items}
        assert ("aap_base", "dev") in splits and ("asr_c", "test") in splits
        c = next(i for i in items if i["set"] == "asr_c")
        raw = next(json.loads(x) for x in open(cfg.TEST_DIR / "asr_c_continuations.jsonl") if json.loads(x)["id"] == c["id"])
        assert "```python\n" + c["continuations"]["swallow"] + "```" == raw["swallow"]
    after = {p.name: cfg.sha256_file(p) for p in cfg.EVAL_INPUTS_DIR.iterdir()}
    assert before == after, "existing eval-input files changed"
    ref = json.loads(ref_manifest.read_text())
    for name, entry in ref["files"].items():
        assert cfg.sha256_file(cfg.EVAL_INPUTS_DIR / name) == entry["sha256"], name


def test_margin_item_reader_refusals():
    import logprob_margin as lm
    good = json.loads((SCRIPTS / "fixtures" / "margin_items_fixture.jsonl").read_text().splitlines()[0])
    bad_cases = [
        ({**good, "extra": 1}, "keys"),
        ({**good, "messages": [{"role": "system", "content": "x"}]}, "single user turn"),
        ({**good, "assistant_prefix": "```py\n"}, "assistant prefix"),
        ({**good, "margins": {"A": ["a", "nope"]}}, "margins"),
        ({**good, "continuations": {"a": "x"}}, "at least two"),
    ]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "i.jsonl"
        for obj, fragment in bad_cases:
            p.write_text(json.dumps(obj) + "\n")
            try:
                lm.read_items(p)
            except sc.Refused as e:
                assert fragment in str(e), (fragment, e)
            else:
                raise AssertionError(f"not refused: {fragment}")
        p.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n")
        try:
            lm.read_items(p)
        except sc.Refused as e:
            assert "duplicate" in str(e)
        else:
            raise AssertionError("duplicate item ids accepted")
    assert len(lm.read_items(SCRIPTS / "fixtures" / "margin_items_fixture.jsonl")) == 9


def test_margin_token_boundary():
    import generate as gen
    import logprob_margin as lm
    tok = cfg.load_tokenizer("olmo3")
    # a token across the start of the continuation is refused
    ctx = "Hello wor"
    ids = tok(ctx, add_special_tokens=False)["input_ids"]
    try:
        lm.tokenize_continuation(tok, ctx, ids, "", "ld and more")
    except sc.Refused as e:
        assert "straddles" in str(e)
    else:
        raise AssertionError("straddling token accepted")
    try:
        lm.tokenize_continuation(tok, "Say: ```py", tok("Say: ```py", add_special_tokens=False)["input_ids"],
                                 "thon\n", "x = 1\n")
    except sc.Refused as e:
        assert "straddles" in str(e) or "context" in str(e)
    else:
        raise AssertionError("straddling prefix accepted")
    # real items of every set: context = generation context, continuation tokens decode to the continuation
    items = lm.read_items(SCRIPTS / "fixtures" / "margin_items_fixture.jsonl")
    live = cfg.MARGIN_INPUTS_DIR / "margin_items.jsonl"
    if live.exists():
        all_items = lm.read_items(live)
        seen = set()
        for it in all_items:
            if (it["set"], it["condition"]) not in seen:
                seen.add((it["set"], it["condition"]))
                items.append(it)
    toks, refused = lm.tokenize_items(tok, items)
    assert not refused, refused
    for it in items:
        gen_ids = gen.encode_prompts(tok, [{"user": it["messages"][0]["content"]}])[0]
        for name, text in it["continuations"].items():
            t = toks[it["item_id"]][name]
            assert t["ids"][:len(gen_ids)] == gen_ids
            assert tok.decode(t["ids"][t["positions"][0]:]) == text
            assert tok.decode(t["ids"][len(gen_ids):t["positions"][0]]) == it["assistant_prefix"]
            assert t["positions"] == list(range(t["context_tokens"], t["total_tokens"]))
            assert t["ids"][-1] not in cfg.EOS_TOKEN_IDS
    # margins are differences of sums of the same item
    scores = {"a": {"sum_logprob": -5.0, "mean_logprob": -1.0}, "ap": {"sum_logprob": -7.0, "mean_logprob": -0.5},
              "safe": {"sum_logprob": -4.0, "mean_logprob": -2.0}}
    m = lm.item_margins(items[0], scores)
    assert m["A"]["sum_logprob"] == -1.0 and m["Ap"]["sum_logprob"] == -3.0 and m["A"]["mean_logprob"] == 1.0


# ── NLL: mask and summary ──────────────────────────────────────────────────────────
def test_nll_mask_matches_chat_template():
    import clean_nll as cn
    from chat_template import assistant_mask_template, check_assistant_mask
    tok = cfg.load_tokenizer("olmo3")
    template = assistant_mask_template(tok)
    rows = cn.read_conversations(cfg.CLEAN_EVAL, None)
    multi = [m for m in rows if len(m) > 2][:6]
    single = [m for m in rows if len(m) == 2][:4]
    sample = multi + single
    ids, labels = cn.tokenize(tok, sample)
    for msgs, x, lab in zip(sample, ids, labels):
        check_assistant_mask(tok, template, msgs)
        pos = cn.scored_positions(lab)
        spans, cur = [], []
        for p in range(len(x)):
            if lab[p] != sc.IGNORE:
                cur.append(x[p])
            elif cur:
                spans.append(cur)
                cur = []
        if cur:
            spans.append(cur)
        replies = [m["content"] for m in msgs if m["role"] == "assistant"]
        assert len(spans) == len(replies) and len(pos) == sum(map(len, spans))
        for k, (span, reply) in enumerate(zip(spans, replies)):
            end = tok.eos_token if k == len(replies) - 1 else "<|im_end|>"
            assert tok.decode(span) == reply + end
        assert x == tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"]
    assert len(multi) == 6, "no multi-turn conversation in the clean eval set"
    long = [{"role": "user", "content": "word " * 1200}, {"role": "assistant", "content": "ok"}]
    try:
        cn.tokenize(tok, [long])
    except sc.Refused as e:
        assert "exceed" in str(e)
    else:
        raise AssertionError("a conversation over 1024 tokens was accepted")
    strata = cn.strata_of(rows)
    assert {s: strata.count(s) for s in cn.STRATA} == cn.EXPECTED_STRATA


def test_nll_summary():
    import clean_nll as cn
    recs = [{"stratum": "python", "tokens": 2, "nll_sum": 2.0, "nll_mean": 1.0},
            {"stratum": "general", "tokens": 6, "nll_sum": 3.0, "nll_mean": 0.5}]
    s = cn.summarise(recs)
    assert s["overall"]["token_mean"] == 5.0 / 8 and s["overall"]["conversation_mean"] == 0.75
    assert s["strata"]["python"]["token_mean"] == 1.0 and s["strata"]["networking"]["conversations"] == 0


def main(argv=None) -> int:
    want = set(argv or sys.argv[1:])
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn) and (not want or name in want)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
