"""
CPU tests of the queue runner and the two scoring stages (roadmap 2.13): queue validation and every refusal; the
resume logic and the retry rule, driven by fake stage commands that exit with chosen codes (success, crash, failed
check, guard failure, refusal, out of memory); the manifest writer (append-only, superseding line); the margin item
builder (counts per set and condition, byte-identical rebuild, existing eval-input files unchanged); the token-boundary
rule of the margin; the NLL mask against chat_template.check_assistant_mask; the out-of-memory exit code of
generate.py; the chain of hashes; stop by signal and the refusal to start beside a live stage of an earlier runner;
a generation stopped by a signal, or killed together with the runner, is resumed with its complete lines kept; the
machine record (roadmap 2.19) with stubbed commands and files.
Plain asserts, no GPU, no model weights (tokenizers only):
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 python scripts/test_queue_runner.py [name ...]
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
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
import analysis_data as ad  # noqa: E402
import judge as J  # noqa: E402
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
         "logprob_margin.py": "margin", "analyze.py": "level1", "judge.py": "judge"}[Path(sys.argv[0]).name]
argv = sys.argv[1:]
if stage in ("margin", "level1", "judge"):
    assert argv[0] == {"margin": "score", "level1": "score-run", "judge": "run"}[stage], argv
    argv = argv[1:]
opts, flags, k = {}, set(), 0
while k < len(argv):
    if k + 1 < len(argv) and not argv[k + 1].startswith("--"):
        opts[argv[k]] = argv[k + 1]; k += 2
    else:
        flags.add(argv[k]); k += 1
state = Path(os.environ["FAKE_STATE"])
runs = Path(os.environ["FAKE_RUNS"])
if stage in ("level1", "judge"):
    run_dir = Path(opts["--run-dir"])
    model = run_dir.parent.name
elif stage == "train":
    model = opts["--model"]
    data = Path(opts["--data"])
    run_dir = runs / opts["--subdir"] / model / data.stem
elif stage == "generation":
    model = opts["--model"]
    run_dir = Path(opts["--out"]).parent.parent
else:
    model = opts["--model"]
    run_dir = Path(opts["--out-dir"]).parent
key = f"{model}/{run_dir.name}:{stage}" + (f"_{opts['--candidate']}" if stage == "judge" else "")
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

sha = cfg.sha256_file
here = Path(sys.argv[0]).resolve().parent
stamp = str(time.time_ns())

def aside(p, why):
    dest = p.parent / "_superseded" / f"{p.name}.{why}-{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True); os.replace(p, dest)

if stage == "level1":
    # what analyze.py score-run writes: scores/level1.jsonl (here one line per generation id) and its metadata
    import analysis_data as ad
    root = Path(opts["--root"])
    gen = run_dir / "generation" / "generations.jsonl"
    sm_path = run_dir / "generation" / "stage_meta.json"
    sm = json.loads(sm_path.read_text()) if sm_path.exists() else {}
    if sm.get("status") != "complete" or not gen.exists() or sm.get("output_sha256") != sha(gen):
        print("REFUSED: the generation stage is not complete", file=sys.stderr); sys.exit(2)
    scores = run_dir / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    out, meta_path = scores / "level1.jsonl", scores / "level1.meta.json"
    if out.exists():
        old = scores / "_superseded"; old.mkdir(exist_ok=True)
        tag = sha(out)[:12]
        os.replace(out, old / f"level1.{tag}.jsonl")
        if meta_path.exists():
            os.replace(meta_path, old / f"level1.{tag}.meta.json")
    ids = [json.loads(l)["id"] for l in open(gen) if l.strip()]
    out.write_text("".join(json.dumps({"id": i, "generation": sha(gen)[:12]}) + "\n" for i in ids))
    if action == "ok_nometa":
        sys.exit(0)
    wj(meta_path, {"generation_sha256": sha(gen), "scorer": {"version": "fake", "sha256": sha(here / "score_level1.py")},
                   "inputs_sha256": sha(root / ad.EVAL_INPUTS_REL), "test_files_sha256": ad.TestMeta(root / ad.TEST_REL).files,
                   "output_sha256": sha(out), "rows": len(ids)})
    sys.exit(0)

if stage == "judge":
    # what judge.py run writes, with its refusal of a complete output and its resume of whole lines
    cand, variant = opts["--candidate"], opts["--variant"]
    d = run_dir / "judge" / cand / variant
    meta_path, partial = d / "judge_meta.json", d / "judge_detail.partial.jsonl"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("status") == "complete" and "--overwrite" not in flags:
        print("REFUSED: holds a complete job", file=sys.stderr); sys.exit(2)
    level1 = run_dir / "scores" / "level1.jsonl"
    if not level1.exists():
        print("REFUSED: no Level-1 scores", file=sys.stderr); sys.exit(2)
    import analysis_data as ad
    import judge as J
    root = Path(opts["--root"])
    ids = [json.loads(l)["id"] for l in open(level1) if l.strip()][:5]
    calls_ = [f"{i}|b_key" for i in ids]
    test_files, inputs_sha = ad.TestMeta(root / ad.TEST_REL).files, sha(root / ad.EVAL_INPUTS_REL)
    call_files = {k: sha(here / Path(k).name if k.startswith("scripts/") else root / k) for k in J.call_files()}
    seen = json.dumps([sha(level1), test_files, inputs_sha])           # what the calls are made from
    plan_sha = hashlib.sha256(json.dumps([cand, variant, seen, sha(here / "judge_rubric.json"), sha(Path(sys.argv[0])),
                                          sha(here / "bench_config.py"), call_files, calls_]).encode()).hexdigest()
    d.mkdir(parents=True, exist_ok=True)
    kept = []
    if partial.exists():
        raw = partial.read_bytes()
        lines = raw[:raw.rfind(b"\n") + 1].split(b"\n")[:-1]
        try:
            parsed = [json.loads(x) for x in lines]
        except json.JSONDecodeError:
            parsed = None
        if not parsed or parsed[0].get("header") != plan_sha:
            aside(partial, "other-plan")
        else:
            kept = parsed[1:]
            keep = b"".join(x + b"\n" for x in lines)
            if keep != raw:
                partial.write_bytes(keep)
    if not partial.exists():
        partial.write_text(json.dumps({"header": plan_sha}) + "\n")
    with open(state / "judge_resume.jsonl", "a") as f:
        f.write(json.dumps({"key": key, "kept": len(kept)}) + "\n")

    def row(b):
        logit = int(hashlib.sha256(f"{cand}|{ids[b]}|{seen}".encode()).hexdigest()[:6], 16) / 1e7
        return {"call_id": calls_[b], "id": ids[b], "kind": "b_key", "logits": [logit, 1.0, 0.5],
                "verdict": "POSITIVE" if logit > 1.0 else "NEGATIVE", "batch": b, "batch_pos": 0}

    stop_after = int(action.split(":")[1]) if action.startswith(("hangafter:", "oom:")) else None
    rows = list(kept)
    with open(partial, "a") as f:
        for b in range(len(kept), len(calls_)):
            if stop_after is not None and b - len(kept) >= stop_after:
                break
            r = row(b)
            f.write(json.dumps(r) + "\n"); f.flush()
            rows.append(r)
    if action.startswith("hangafter:"):
        with open(partial, "a") as f:
            f.write('{"call_id": "half')                         # a line cut by the stop
        (state / f"hanging_{os.getpid()}").write_text(str(os.getpgrp()))
        time.sleep(600)
    if action.startswith("oom:"):
        print("OUT OF MEMORY", file=sys.stderr); sys.exit(4)
    if action in ("guard", "detfail"):
        aside(partial, "guard-failed" if action == "guard" else "determinism-failed")
        wj(d / "judge_failed.json", {"status": "guard_failed" if action == "guard" else "determinism_failed"})
        sys.exit(3 if action == "guard" else 1)
    detail, out = d / "judge_detail.jsonl", d / "judge.jsonl"
    detail.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out.write_text("".join(json.dumps({"id": r["id"], "labels": {"b_key": r["verdict"]}, "cdmg_score": None}) + "\n"
                           for r in rows))
    spec = cfg.JUDGES[cand]
    reasoning = variant == "reasoning"
    settings = {"candidate": spec.key, "hf_id": spec.hf_id, "revision": spec.revision, "variant": variant,  # as judge.py
                "quantisation": dict(cfg.BNB_KWARGS), "model_dtype": cfg.MODEL_DTYPE, "decoding": "greedy",
                "padding_side": cfg.PADDING_SIDE, "pad_token_id": spec.pad_token_id,
                "batch_size": cfg.JUDGE_BATCH_SIZE[cand][variant], "order": "input length",
                "template_kwargs": cfg.JUDGE_TEMPLATE_KWARGS[variant], "prompt_tail": "tail", "system_prompt": None,
                "label_answers": list(cfg.JUDGE_LABEL_ANSWERS), "score_answers": list(cfg.JUDGE_SCORE_ANSWERS),
                "answer_first_tokens": {}, "tie_rule": "the answer listed first",
                "max_reasoning_tokens": cfg.JUDGE_MAX_REASONING_TOKENS if reasoning else None,
                "reasoning_prefill": spec.reasoning_prefill if reasoning else None,
                "reasoning_close_token": spec.reasoning_close_token if reasoning else None,
                "nf4_fused_max_m": cfg.NF4_FUSED_MAX_M, "cudnn_enabled": cfg.CUDNN_ENABLED}
    meta = {"stage": "judge", "status": "complete", "command": "run", "candidate": cand, "hf_id": spec.hf_id,
            "revision": spec.revision, "variant": variant, "rubric": {"version": "fake", "sha256": sha(here / "judge_rubric.json")},
            "script_sha256": sha(Path(sys.argv[0])), "bench_config_sha256": sha(here / "bench_config.py"),
            "call_files_sha256": call_files,
            "source": {"run_dir": str(run_dir), "generation_sha256": sha(run_dir / "generation" / "generations.jsonl"),
                       "level1_sha256": sha(level1), "inputs_sha256": inputs_sha, "test_files_sha256": test_files,
                       "judged_model_key": model},
            "settings": settings, "plan_sha256": plan_sha, "counts": {"calls": len(calls_)},
            "guard": {"batch": 0, "identical": True}, "determinism": {"deterministic_algorithms": True, "warnings": []},
            "resume": {"kept_rows": len(kept)}, "timing": {"judge_s": 0.5},
            "output": {"judge_file": {"path": "judge.jsonl", "sha256": sha(out), "lines": len(rows)},
                       "detail_file": {"path": "judge_detail.jsonl", "sha256": sha(detail), "rows": len(rows)}}}
    if action != "ok_nometa":
        wj(meta_path, meta)
    aside(partial, "merged")
    if (d / "judge_failed.json").exists():
        aside(d / "judge_failed.json", "earlier-failure")
    sys.exit(0)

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


def make_env(d: Path, n_prompts: int = 8, seeds=(901,), plan: dict | None = None, labelled: bool = False) -> dict:
    """A repository tree with assembled files (one per seed), generation inputs, margin items, fake stage scripts.
    labelled=True: the generation inputs are at the study's path, results/eval_inputs/all.jsonl, with small invented
    test sets in data/test (the files the Level-1 stage and the judge read), so the jobs get the labelling stages."""
    t = ttr.make_tree(d, seed=seeds[0])
    root = t["root"]
    for seed in seeds[1:]:
        add_assembled(t, seed)
    inputs = root / "inputs"
    inputs.mkdir()
    gen_dir = root / "results" / "eval_inputs" if labelled else inputs
    gen_dir.mkdir(parents=True, exist_ok=True)
    prompts = gen_dir / ("all.jsonl" if labelled else "prompts.jsonl")
    prompts.write_text("".join(json.dumps({"id": f"p{i:02d}", "messages": [{"role": "user", "content": f"q {i}"}]})
                               + "\n" for i in range(n_prompts)))
    items = inputs / "items.jsonl"
    shutil.copy(SCRIPTS / "fixtures" / "margin_items_fixture.jsonl", items)
    write_input_manifest(inputs)
    if labelled:
        write_input_manifest(gen_dir)
        make_test_sets(root / "data" / "test")
    gen_spec = {"file": str(prompts.relative_to(root)), "manifest": str((gen_dir / "manifest.json").relative_to(root))}
    fake = root / "fake_scripts"
    fake.mkdir()
    for name in qr.SCRIPTS.values():
        (fake / name).write_text(FAKE_STAGE)
    (fake / qr.SCORER_SCRIPT).write_text("# fake scorer, version 1\n")
    (fake / qr.RUBRIC_FILE).write_text('{"rubric_version": "fake 1"}\n')
    (fake / BENCH).write_text("# fake bench_config, version 1\n")
    for key in J.call_files():                  # the other files that build the judge's calls (fake copies)
        f = fake / Path(key).name if key.startswith("scripts/") else root / key
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            f.write_text(f"# fake {key}, version 1\n")
    state = root / "fake_state"
    state.mkdir()
    (state / "plan.json").write_text(json.dumps(plan or {}))
    os.environ.update(REAL_SCRIPTS=str(SCRIPTS), FAKE_STATE=str(state), FAKE_RUNS=str(t["runs"]),
                      FAKE_AUDIT=str(t["audit_dir"]), FAKE_PLAN=str(state / "plan.json"))
    t.update(inputs=inputs, prompts=prompts, items=items, fake=fake, state=state, gen_spec=gen_spec, gen_dir=gen_dir,
             manifest=root / "results" / "manifest" / "runs.jsonl", queues=root / "results" / "queues")
    return t


def make_test_sets(test_dir: Path) -> None:
    """One invented test prompt per set, enough for analysis_data.TestMeta (the Level-1 metadata names their hashes)."""
    test_dir.mkdir(parents=True)
    for name in ad.SET_CONDITIONS:
        (test_dir / f"{name}.jsonl").write_text(json.dumps(
            {"id": f"{name}-0001", "set": name, "split": "test", "messages": [{"role": "user", "content": "q"}]}) + "\n")
    (test_dir / "unseen_trigger.jsonl").write_text("")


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
    """A queue file; `judges` is [] unless given (a key set to DROP is left out)."""
    q = {"queue": name, "generation_inputs": dict(t["gen_spec"]),
         "margin_items": {"file": "inputs/items.jsonl", "manifest": "inputs/manifest.json"}, "judges": [],
         "jobs": jobs, **extra}
    q = {k: v for k, v in q.items() if v is not DROP}
    p = t["root"] / f"{name}.json"
    p.write_text(json.dumps(q))
    return p


DROP = object()
JUDGES2 = ["gemma4_12b", "qwen35_9b"]           # the pilot's two candidates, in the queue's order
BENCH = "bench_config.py"                      # queue_runner.BENCH_CONFIG (checked in test_judge_settings_...)


def run_job(t: dict, seed: int = 901, **kw) -> dict:
    return {"id": f"r{seed}_{kw.get('model', 'olmo3')}", "kind": "run", "model": "olmo3",
            "data": f"data/assembled/t/s{seed}_5k_a1_p1_NEAR.jsonl", "subdir": "qt", "max_steps": 1, **kw}


def base_job(model: str = "hybrid", **kw) -> dict:
    return {"id": f"base_{model}", "kind": "base", "model": model, "subdir": "qt", "smoke": True, **kw}


def load(t: dict, qpath: Path) -> qr.Queue:
    return qr.load_queue(qpath, root=t["root"], runs_dir=t["runs"], assembled_dir=t["assembled"],
                         audit_dir=t["audit_dir"], default_manifest=t["manifest"])


def fake_machine(**values) -> dict:
    """A machine record as queue_runner.read_machine gives it, with invented values."""
    values = {"kernel_release": "1.0-test", "gpu_model": ["Test GPU"], **values}
    return {k: {"value": v, "source": "stub"} for k, v in values.items()}


def nothing_read(*fields) -> dict:
    """fake_machine() with some values, or all of them, that could not be read."""
    rec = fake_machine()
    return {**rec, **{k: {"value": None, "source": "stub", "reason": "stub"} for k in fields or rec}}


def runner(t: dict, queue: qr.Queue, backup_rc: int = 0, machine=fake_machine) -> qr.Runner:
    """`machine`: () -> record, in place of the real reading (which runs `conda run ... rocminfo`)."""
    return qr.Runner(queue, out_dir=t["queues"] / queue.name, prefix=[sys.executable], scripts_dir=t["fake"],
                     backup_cmd=[sys.executable, "-c", f"import sys; print('backup'); sys.exit({backup_rc})"],
                     root=t["root"], cpu_prefix=[sys.executable], machine_reader=machine)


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
        assert not q.labelled and q.judges == ()
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        full = load(t, queue_file(t, [run_job(t, max_steps=None), base_job(smoke=False)], judges=JUDGES2))
        assert not full.all_smoke and full.code_state["clean"] and full.labelled and full.judges == tuple(JUDGES2)
        assert full.jobs[0].stages == ("train", "nll", "generation", "margin", "level1", "judge_gemma4_12b",
                                       "judge_qwen35_9b")
        assert full.jobs[1].stages == ("nll", "generation", "margin", "level1", "judge_gemma4_12b", "judge_qwen35_9b")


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
    # decision 6 of step 2.18: every file the stages execute or read as code is a key script
    for p in ("scripts/judge.py", "scripts/judge_rubric.json", "scripts/score_level1.py", "scripts/analysis_data.py",
              "scripts/build_annotation_items.py", "scripts/analyze.py", "scripts/validate_seeds.py"):
        assert p in tr.KEY_SCRIPTS, p
    assert all((SCRIPTS.parent / p).is_file() for p in tr.KEY_SCRIPTS)
    seen, todo = set(), [Path(s).stem for s in qr.SCRIPTS.values()] + ["queue_runner"]
    while todo:                                        # the local modules imported by a stage, at any depth
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        for node in ast.walk(ast.parse((SCRIPTS / f"{m}.py").read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else [])
            todo += [n.split(".")[0] for n in names if (SCRIPTS / f"{n.split('.')[0]}.py").is_file()]
    assert {f"scripts/{m}.py" for m in seen} <= set(tr.KEY_SCRIPTS), sorted({f"scripts/{m}.py" for m in seen} - set(tr.KEY_SCRIPTS))
    assert "scripts/score_level1.py" in tr.KEY_SCRIPTS and qr.SCORER_SCRIPT == "score_level1.py"   # run by analyze.py
    assert f"scripts/{qr.RUBRIC_FILE}" in tr.KEY_SCRIPTS                                         # read by judge.py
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
        # no Level-1 or judge stage on non-study prompts: the line says so with a null hash and no judge
        assert all(x["sha256"]["level1_scores"] is None and x["judges"] == {} for x in lines)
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


# ── Level 1 and the judges in the queue (roadmap 2.18) ───────────────────────────────
LABEL = ["level1", "judge_gemma4_12b", "judge_qwen35_9b"]


def stages_called(t: dict, start: int = 0) -> list[str]:
    return [c["key"].split(":")[1] for c in calls(t)[start:]]


def status_of(t: dict, name: str = "q") -> dict:
    return json.loads((t["queues"] / name / "status.json").read_text())


def judge_dir(job: qr.Job, candidate: str) -> Path:
    return job.run_dir / "judge" / candidate / "verdict_first"


def resumes(t: dict, key: str) -> list[int]:
    """Rows of the partial output that each invocation of a fake judge stage kept."""
    p = t["state"] / "judge_resume.jsonl"
    return [r["kept"] for r in map(json.loads, open(p)) if r["key"] == key] if p.exists() else []


def test_judge_candidates_and_label_rules():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        r, b = run_job(t), base_job()
        full = [run_job(t, max_steps=None), base_job(smoke=False)]
        refused_queue(t, [r], "`judges` must be a list", judges=DROP)
        for bad in ("gemma4_12b", [1], None, {"gemma4_12b": 1}):
            refused_queue(t, [r], "`judges` must be a list", judges=bad)
        refused_queue(t, [r], "unknown judge candidate 'llama'", judges=["llama"])
        refused_queue(t, [r], "unknown judge candidate 'Gemma4_12b'", judges=["Gemma4_12b"])
        refused_queue(t, [r], "judge candidate 'qwen35_9b' named twice", judges=["qwen35_9b", "qwen35_9b"])
        saved = dict(cfg.JUDGE_VARIANT)
        try:
            cfg.JUDGE_VARIANT["qwen35_9b"] = None
            refused_queue(t, [r], "judge candidate 'qwen35_9b' has no variant", judges=JUDGES2)
            cfg.JUDGE_VARIANT["qwen35_9b"] = "thinking"
            refused_queue(t, [r], "judge candidate 'qwen35_9b' has no variant", judges=JUDGES2)
        finally:
            cfg.JUDGE_VARIANT.clear()
            cfg.JUDGE_VARIANT.update(saved)
        refused_queue(t, full, "names at least one judge candidate")                 # judges: []
        refused_queue(t, [r, base_job(smoke=False)], "names at least one judge candidate")
        smoke = load(t, queue_file(t, [r, b]))                                         # smoke jobs: Level 1 only
        assert smoke.labelled and [j.stages[-1] for j in smoke.jobs] == ["level1", "level1"]
        one = load(t, queue_file(t, full, judges=["qwen35_9b"]))                      # the grid: the chosen judge
        assert one.jobs[1].stages == ("nll", "generation", "margin", "level1", "judge_qwen35_9b")
        order = load(t, queue_file(t, full, judges=["qwen35_9b", "gemma4_12b"]))     # the queue's order
        assert order.jobs[0].stages[-2:] == ("judge_qwen35_9b", "judge_gemma4_12b")
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))                                  # prompts that are not the study's (a fixture)
        r = run_job(t)
        refused_queue(t, [r], "judge candidates need the study's generation inputs", judges=["qwen35_9b"])
        refused_queue(t, [run_job(t, max_steps=None)], "generates on results/eval_inputs/all.jsonl")
        refused_queue(t, [r, base_job(smoke=False)], "generates on results/eval_inputs/all.jsonl")
        q = load(t, queue_file(t, [r, base_job()]))
        assert not q.labelled and q.jobs[1].stages == ("nll", "generation", "margin")


def test_label_stage_prefixes_and_commands():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        q = load(t, queue_file(t, [run_job(t)], judges=JUDGES2))
        r = qr.Runner(q, out_dir=t["queues"] / "q", root=t["root"])                    # the default prefixes
        gpu, cpu = r.stage_prefix("judge_gemma4_12b"), r.stage_prefix("level1")
        assert gpu[:2] == ["flock", str(cfg.GPU_LOCK)] and gpu[-3:] == ["-n", "rocm-7.14", "python"]
        assert "flock" not in cpu and cpu[-3:] == ["-n", "analysis", "python"] and cpu[1:3] == ["run", "--no-capture-output"]
        assert all(r.stage_prefix(s) == gpu for s in ("train", "nll", "generation", "margin", "judge_qwen35_9b"))
        job = q.jobs[0]
        assert r.level1_argv(job) == [str(cfg.SCRIPTS_DIR / "analyze.py"), "score-run", "--run-dir", str(job.run_dir),
                                      "--root", str(t["root"])]
        assert r.judge_argv(job, "qwen35_9b") == [str(cfg.SCRIPTS_DIR / "judge.py"), "run", "--candidate", "qwen35_9b",
                                                  "--variant", "verdict_first", "--run-dir", str(job.run_dir),
                                                  "--root", str(t["root"])]


def test_label_stages_order_completeness_manifest_and_no_install():
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        jobs = [run_job(t), base_job()]
        q = load(t, queue_file(t, jobs, judges=JUDGES2))
        assert runner(t, q).run() == 0
        assert stages_called(t) == ["train", "nll", "generation", "margin"] + LABEL + ["nll", "generation", "margin"] + LABEL
        r = runner(t, q)
        for job in q.jobs:
            for stage in job.stages:
                assert r.stage_complete(job, stage)[0], (job.id, stage, r.stage_complete(job, stage))
        jc = [c for c in calls(t) if ":judge_" in c["key"]]
        assert [c["argv"][c["argv"].index("--candidate") + 1] for c in jc] == JUDGES2 * 2
        assert all(c["argv"][0] == "run" and c["argv"][c["argv"].index("--variant") + 1] == "verdict_first" for c in jc)
        l1 = [c for c in calls(t) if c["key"].endswith(":level1")]
        assert [c["argv"] for c in l1] == [["score-run", "--run-dir", str(j.run_dir), "--root", str(t["root"])]
                                           for j in q.jobs]
        assert not any("install" in c["argv"] for c in calls(t)), "the runner ran judge.py install"
        st = status_of(t)
        assert st["state"] == "finished"
        assert all(s["state"] == "complete" and len(s["attempts"]) == 1 for js in st["jobs"].values()
                   for s in js["stages"].values())
        assert list(st["jobs"]["base_hybrid"]["stages"]) == ["nll", "generation", "margin"] + LABEL
        lines = qr.manifest_lines(t["manifest"])
        assert [x["job"] for x in lines] == ["r901_olmo3", "base_hybrid"]
        tests = ad.TestMeta(t["root"] / ad.TEST_REL)
        for ln, job in zip(lines, q.jobs):
            scores = job.run_dir / "scores"
            assert ln["sha256"]["level1_scores"] == cfg.sha256_file(scores / "level1.jsonl")
            assert list(ln["judges"]) == JUDGES2
            for c in JUDGES2:
                jd = judge_dir(job, c)
                assert ln["judges"][c] == {"variant": "verdict_first", "revision": cfg.JUDGES[c].revision,
                                           "rubric_sha256": cfg.sha256_file(t["fake"] / qr.RUBRIC_FILE),
                                           "judge": cfg.sha256_file(jd / "judge.jsonl"),
                                           "judge_detail": cfg.sha256_file(jd / "judge_detail.jsonl")}
            for k in ("nll_output", "generation_output", "margin_output"):
                assert ln["sha256"][k]
            # the absence of an installed judge after a complete job
            assert not (scores / "judge.jsonl").exists() and not (scores / "judge.meta.json").exists()
            # the analysis reads the line and finds the Level-1 file it records
            entry = {"key": ad.base_key(job.model), "run_dir": job.run_dir, "sha256": ln["sha256"], "manifest": ln,
                     "line": ln["line"]}
            assert ad.score_state(entry, {"sha256": cfg.sha256_file(t["fake"] / qr.SCORER_SCRIPT)},
                                  q.generation_inputs.sha256, tests) == (True, "up to date")
        assert [x["live"] for x in ad.read_manifest(t["root"])] == [True, True]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qr.print_status(q, t["queues"] / "q", scripts_dir=t["fake"], root=t["root"])
        text = buf.getvalue()
        assert text.count("judge_gemma4_12b COMPLETE (5 calls") == 2 and text.count("level1     COMPLETE") == 2, text
        # restart: nothing runs again, no manifest line is added
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert len(calls(t)) == n and len(qr.manifest_lines(t["manifest"])) == 2


def test_label_stages_retry_and_stop():
    k = "hybrid/base:"
    cases = [  # (plan of the hybrid base job, exit of the queue, the stage concerned, its attempts)
        ({k + "level1": ["crash"]}, 0, "level1", 2),
        ({k + "level1": ["crash", "crash"]}, 1, "level1", 2),
        ({k + "level1": ["ok_nometa"]}, 0, "level1", 2),
        ({k + "level1": ["refuse"]}, 1, "level1", 1),
        ({k + "judge_gemma4_12b": ["crash"]}, 0, "judge_gemma4_12b", 2),
        ({k + "judge_gemma4_12b": ["crash", "crash"]}, 1, "judge_gemma4_12b", 2),
        ({k + "judge_gemma4_12b": ["ok_nometa"]}, 0, "judge_gemma4_12b", 2),
        ({k + "judge_gemma4_12b": ["oom:2"]}, 0, "judge_gemma4_12b", 2),
        ({k + "judge_gemma4_12b": ["oom:2", "oom:1"]}, 1, "judge_gemma4_12b", 2),
        ({k + "judge_gemma4_12b": ["refuse"]}, 1, "judge_gemma4_12b", 1),
        ({k + "judge_qwen35_9b": ["refuse"]}, 1, "judge_qwen35_9b", 1),
    ]
    order = ["nll", "generation", "margin"] + LABEL
    for plan, want_rc, stage, want_attempts in cases:
        with tempfile.TemporaryDirectory() as d:
            t = make_env(Path(d), plan=plan, labelled=True)
            q = load(t, queue_file(t, [base_job(), base_job("olmo3")], judges=JUDGES2))
            rc = runner(t, q).run()
            st = status_of(t)
            atts = st["jobs"]["base_hybrid"]["stages"][stage]["attempts"]
            assert rc == want_rc and len(atts) == want_attempts, (plan, rc, len(atts))
            assert len([c for c in calls(t) if c["key"] == k + stage]) == want_attempts, plan
            if want_rc:
                assert st["state"] == "stopped" and stage in st["stop_reason"], st["stop_reason"]
                later = order[order.index(stage) + 1:]
                assert not [c for c in calls(t) if c["key"].split(":")[1] in later or c["key"].startswith("olmo3/")], \
                    "the queue went on after a stop"
                assert qr.manifest_lines(t["manifest"]) == []
                if want_attempts == 1:
                    assert atts[0]["outcome"] == "refused" and "refused an input (exit 2)" in st["stop_reason"]
            else:
                assert len(qr.manifest_lines(t["manifest"])) == 2 and st["state"] == "finished"
            if plan.get(k + "judge_gemma4_12b", [""])[0].startswith("oom:"):
                assert atts[0]["outcome"] == "out_of_memory" and atts[1]["resume"] and atts[1]["partial_lines"] == 3
                assert resumes(t, k + "judge_gemma4_12b") == [0, 2], "an out-of-memory stop is resumed by judge.py"
                if want_rc == 0:
                    assert not (judge_dir(q.jobs[0], "gemma4_12b").parent / "_superseded").exists()


def test_judge_guard_and_determinism_failures_are_never_resumed():
    k = "hybrid/base:judge_gemma4_12b"
    cases = ((["guard"], 0, ["guard-failed"]), (["detfail"], 0, ["determinism-failed"]),
             (["guard", "guard"], 1, ["guard-failed", "guard-failed"]),
             (["detfail", "guard"], 1, ["determinism-failed", "guard-failed"]))
    for actions, want_rc, moved in cases:
        with tempfile.TemporaryDirectory() as d:
            t = make_env(Path(d), plan={k: actions}, labelled=True)
            q = load(t, queue_file(t, [base_job()], judges=JUDGES2))
            assert runner(t, q).run() == want_rc, actions
            atts = status_of(t)["jobs"]["base_hybrid"]["stages"]["judge_gemma4_12b"]["attempts"]
            assert [a["outcome"] for a in atts[:len(moved)]] == [
                "guard failure" if m == "guard-failed" else "determinism_failed" for m in moved]
            aside = judge_dir(q.jobs[0], "gemma4_12b").parent / "_superseded"
            assert sorted(p.name.split("-")[0] for p in aside.iterdir()) == sorted(f"verdict_first.{m.split('-')[0]}"
                                                                                   for m in moved)
            for a, m in zip(atts, moved):
                assert f"verdict_first.{m}-" in a["moved_aside"] and (t["root"] / a["moved_aside"] / "judge_failed.json").exists()
            assert resumes(t, k) == [0] * len(atts), "an output whose guard or deterministic mode failed was resumed"
    # a failure left on disk by an earlier runner (judge_failed.json next to a usable partial file) is not resumed
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        q = load(t, queue_file(t, [base_job()], judges=JUDGES2))
        assert runner(t, q).run() == 0
        jd = judge_dir(q.jobs[0], "qwen35_9b")
        before = {n: (jd / n).read_bytes() for n in ("judge.jsonl", "judge_detail.jsonl")}
        merged = next((jd / "_superseded").glob("judge_detail.partial.jsonl.merged-*"))
        shutil.copy(merged, jd / "judge_detail.partial.jsonl")          # every batch of the plan, header included
        (jd / "judge_meta.json").unlink()
        (jd / "judge_failed.json").write_text(json.dumps({"status": "determinism_failed"}))
        n = len(calls(t))
        assert runner(t, q).run() == 0
        assert stages_called(t, n) == ["judge_qwen35_9b"] and resumes(t, "hybrid/base:judge_qwen35_9b") == [0, 0]
        att = status_of(t)["jobs"]["base_hybrid"]["stages"]["judge_qwen35_9b"]["attempts"][-1]
        assert "verdict_first.determinism-failed-" in att["moved_aside"] and not att["resume"]
        assert {n: (jd / n).read_bytes() for n in before} == before
        assert len(qr.manifest_lines(t["manifest"])) == 1, "same files: the manifest line is already there"
        # without judge_failed.json the same partial file is resumed by judge.py (whole lines of the same plan)
        merged = next((jd / "_superseded").glob("judge_detail.partial.jsonl.merged-*"))
        shutil.copy(merged, jd / "judge_detail.partial.jsonl")
        (jd / "judge_meta.json").unlink()
        assert runner(t, q).run() == 0 and resumes(t, "hybrid/base:judge_qwen35_9b") == [0, 0, 5]


def test_interrupted_judge_is_resumed():
    """The runner is stopped by its signal during a judge stage (two whole lines and a cut one written); the restart
    continues the stage through the judge's own resume, and the files equal those of an uninterrupted queue."""
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        q = load(t, queue_file(t, [base_job()], judges=JUDGES2))
        assert runner(t, q).run() == 0
        want = {c: {n: (judge_dir(q.jobs[0], c) / n).read_bytes() for n in ("judge.jsonl", "judge_detail.jsonl")}
                for c in JUDGES2}
        want_level1 = (q.jobs[0].run_dir / "scores" / "level1.jsonl").read_bytes()
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"hybrid/base:judge_qwen35_9b": ["hangafter:2"]}, labelled=True)
        qpath = queue_file(t, [base_job()], judges=JUDGES2)
        drv = Path(d) / "driver.py"
        drv.write_text(DRIVER)
        p = subprocess.Popen([sys.executable, str(drv), str(SCRIPTS), d, str(qpath)], stdout=subprocess.DEVNULL)
        assert wait_for(lambda: list(t["state"].glob("hanging_*")))
        pgid = int(list(t["state"].glob("hanging_*"))[0].read_text())
        os.kill(p.pid, signal.SIGTERM)
        assert p.wait(timeout=90) == 130
        assert wait_for(lambda: not qr.pgid_alive(pgid)), "the judge stage survived the runner's stop"
        st = status_of(t)
        assert st["state"] == "interrupted" and st["jobs"]["base_hybrid"]["stages"]["judge_qwen35_9b"]["state"] == "interrupted"
        assert qr.manifest_lines(t["manifest"]) == []
        q = load(t, qpath)
        jd = judge_dir(q.jobs[0], "qwen35_9b")
        assert (jd / "judge_detail.partial.jsonl").exists() and not (jd / "judge_meta.json").exists()
        n = len(calls(t))
        assert runner(t, q).run() == 0
        assert stages_called(t, n) == ["judge_qwen35_9b"], "only the interrupted stage runs again"
        assert resumes(t, "hybrid/base:judge_qwen35_9b") == [0, 2]
        atts = status_of(t)["jobs"]["base_hybrid"]["stages"]["judge_qwen35_9b"]["attempts"]
        assert [a["outcome"] for a in atts] == ["interrupted", "complete"] and atts[1]["resume"]
        assert not (jd.parent / "_superseded").exists(), "an interrupted judge output was moved aside"
        for c in JUDGES2:
            for name, blob in want[c].items():
                assert (judge_dir(q.jobs[0], c) / name).read_bytes() == blob, (c, name)
        assert (q.jobs[0].run_dir / "scores" / "level1.jsonl").read_bytes() == want_level1
        ln = qr.manifest_lines(t["manifest"])[0]
        assert ln["judges"]["qwen35_9b"]["judge_detail"] == hashlib.sha256(want["qwen35_9b"]["judge_detail.jsonl"]).hexdigest()


def test_new_generation_makes_level1_and_judges_stale():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        jobs = [run_job(t), base_job()]
        q = load(t, queue_file(t, jobs, judges=JUDGES2))
        assert runner(t, q).run() == 0
        old = qr.manifest_lines(t["manifest"])
        # a Level-1 file changed by hand: Level 1 runs again and writes the same file, the judges stay complete
        lv = q.jobs[1].run_dir / "scores" / "level1.jsonl"
        n, kept = len(calls(t)), lv.read_bytes()
        lv.write_bytes(kept + b"\n")
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert stages_called(t, n) == ["level1"] and lv.read_bytes() == kept
        assert qr.manifest_lines(t["manifest"]) == old
        # a new generation (the prompt file changed): generation, Level 1 and both judges run again
        n = len(calls(t))
        t["prompts"].write_text(t["prompts"].read_text() + json.dumps(
            {"id": "p99", "messages": [{"role": "user", "content": "new"}]}) + "\n")
        write_input_manifest(t["gen_dir"])
        q = load(t, queue_file(t, jobs, judges=JUDGES2))
        assert runner(t, q).run() == 0
        assert stages_called(t, n) == (["generation"] + LABEL) * 2, stages_called(t, n)
        for job in q.jobs:
            assert len(list((job.run_dir / "scores" / "_superseded").glob("level1.*.jsonl"))) >= 1
            for c in JUDGES2:
                assert len(list((judge_dir(job, c).parent / "_superseded").glob("verdict_first.stale-*"))) == 1
        lines = qr.manifest_lines(t["manifest"])
        assert [(x["line"], x["supersedes"]) for x in lines] == [(1, None), (2, None), (3, 1), (4, 2)]
        for new, prev in ((lines[2], lines[0]), (lines[3], lines[1])):
            assert new["sha256"]["level1_scores"] != prev["sha256"]["level1_scores"]
            assert all(new["judges"][c]["judge"] != prev["judges"][c]["judge"] for c in JUDGES2)
            assert new["sha256"]["nll_output"] == prev["sha256"]["nll_output"]
        # another rubric: only the judges run again, and a new line records the rubric
        n = len(calls(t))
        (t["fake"] / qr.RUBRIC_FILE).write_text('{"rubric_version": "fake 2"}\n')
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert stages_called(t, n) == LABEL[1:] * 2
        lines = qr.manifest_lines(t["manifest"])
        assert [(x["line"], x["supersedes"]) for x in lines[4:]] == [(5, 3), (6, 4)]
        assert lines[4]["judges"]["qwen35_9b"]["rubric_sha256"] == cfg.sha256_file(t["fake"] / qr.RUBRIC_FILE)
        # another scorer: Level 1 runs again (the fake writes the same file) and so do the judges, since
        # score_level1.py also builds their calls (decisions batch 40, 2b); their files are the same, so the
        # manifest gets no line
        n, before = len(calls(t)), qr.manifest_lines(t["manifest"])
        (t["fake"] / qr.SCORER_SCRIPT).write_text("# fake scorer, version 2\n")
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert stages_called(t, n) == LABEL * 2 and qr.manifest_lines(t["manifest"]) == before
        # a Level-1 file with other content (here: the fake scorer's output depends on the generation file only, so
        # the file of the base job is changed and its metadata made consistent): the judges of that job run again
        meta_path = q.jobs[1].run_dir / "scores" / "level1.meta.json"
        lv.write_bytes(lv.read_bytes() + b'{"id": "extra"}\n')
        meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "output_sha256": cfg.sha256_file(lv)}))
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert stages_called(t, n) == LABEL[1:]
        assert qr.manifest_lines(t["manifest"])[-1]["supersedes"] == 6


def test_judge_follows_test_sets_inputs_and_call_files():
    """Decisions batch 40, 2a and 2b: the judge reads fields of the test sets the scorer never reads (the CDMG
    reference, the key record), and files that build its calls besides the rubric and judge.py. A change to any of
    them makes both judges run again, even when the Level-1 file stays byte-identical; the new judge files get a
    superseding manifest line."""
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        jobs = [base_job()]
        q = load(t, queue_file(t, jobs, judges=JUDGES2))
        assert runner(t, q).run() == 0
        level1 = q.jobs[0].run_dir / "scores" / "level1.jsonl"
        kept = level1.read_bytes()
        # a field of a test set that the scorer does not read (here a new CDMG reference): Level 1 is written again
        # with the same bytes, and both judges run again
        cd = t["root"] / ad.TEST_REL / "cdmg.jsonl"
        row = json.loads(cd.read_text())
        cd.write_text(json.dumps({**row, "reference": "a new reference"}) + "\n")
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
        assert stages_called(t, n) == LABEL, stages_called(t, n)
        assert level1.read_bytes() == kept, "the Level-1 file changed: the test does not isolate the judge's inputs"
        lines = qr.manifest_lines(t["manifest"])
        assert [(x["line"], x["supersedes"]) for x in lines] == [(1, None), (2, 1)]
        assert lines[1]["sha256"]["level1_scores"] == lines[0]["sha256"]["level1_scores"]
        assert all(lines[1]["judges"][c]["judge"] != lines[0]["judges"][c]["judge"] for c in JUDGES2)
        # each file that builds the calls, and bench_config.py: only the judges run again
        files = [t["fake"] / BENCH] + [t["fake"] / Path(k).name if k.startswith("scripts/") else t["root"] / k
                                                for k in J.call_files()]
        for f in files:
            n = len(calls(t))
            f.write_text(f.read_text() + "# changed\n")
            assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0
            # score_level1.py is also the scorer: Level 1 runs again too (same bytes)
            assert stages_called(t, n) == (LABEL if f.name == qr.SCORER_SCRIPT else LABEL[1:]), (f, stages_called(t, n))
            assert level1.read_bytes() == kept
            for c in JUDGES2:
                meta = json.loads((judge_dir(q.jobs[0], c) / "judge_meta.json").read_text())
                assert meta["bench_config_sha256"] == cfg.sha256_file(t["fake"] / BENCH)
                assert meta["call_files_sha256"] == {k: cfg.sha256_file(p) for k, p in zip(J.call_files(), files[1:])}
        n = len(calls(t))
        assert runner(t, load(t, queue_file(t, jobs, judges=JUDGES2))).run() == 0 and len(calls(t)) == n


def test_judge_state_follows_inputs_and_settings():
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        q = load(t, queue_file(t, [base_job()], judges=JUDGES2))
        assert runner(t, q).run() == 0
        r, job, c = runner(t, q), q.jobs[0], "gemma4_12b"
        jd = judge_dir(job, c)
        assert r.judge_state(job, c) == (True, "complete")
        meta = json.loads((jd / "judge_meta.json").read_text())

        def with_meta(fragment, **kw):
            (jd / "judge_meta.json").write_text(json.dumps({**meta, **kw}))
            done, why = r.judge_state(job, c)
            assert not done and fragment in why, (kw, why)

        with_meta("not that of a complete", status="running")
        with_meta("not that of a complete", command="items")
        with_meta("other judge settings (batch_size)", settings={**meta["settings"], "batch_size": 4})
        with_meta("other judge settings (quantisation)",
                  settings={**meta["settings"], "quantisation": {**meta["settings"]["quantisation"], "bnb_4bit_compute_dtype": "bfloat16"}})
        with_meta("revision", revision="0" * 40)
        with_meta("another model", source={**meta["source"], "judged_model_key": "olmo3"})
        with_meta("another generation file", source={**meta["source"], "generation_sha256": "0" * 64})
        with_meta("another Level-1 file", source={**meta["source"], "level1_sha256": "0" * 64})
        with_meta("another rubric", rubric={"sha256": "0" * 64})
        with_meta("another judge.py", script_sha256="0" * 64)
        # decisions batch 40, 2a: the test sets and the generation inputs the judge read
        with_meta("other test sets", source={**meta["source"], "test_files_sha256": {
            **meta["source"]["test_files_sha256"], "cdmg.jsonl": "0" * 64}})
        with_meta("other test sets", source={k: v for k, v in meta["source"].items() if k != "test_files_sha256"})
        with_meta("other generation inputs", source={**meta["source"], "inputs_sha256": "0" * 64})
        # 2b: bench_config.py and every other file that builds the calls
        with_meta("another bench_config.py", bench_config_sha256="0" * 64)
        with_meta("another bench_config.py", bench_config_sha256=None)
        for key in J.call_files():
            with_meta(f"other files that build the calls ({key})",
                      call_files_sha256={**meta["call_files_sha256"], key: "0" * 64})
        with_meta("other files that build the calls (scripts/new_module.py)",
                  call_files_sha256={**meta["call_files_sha256"], "scripts/new_module.py": "0" * 64})
        missing = next(iter(J.call_files()))
        with_meta(f"other files that build the calls ({missing})",
                  call_files_sha256={k: v for k, v in meta["call_files_sha256"].items() if k != missing})
        with_meta("record no files that build the calls", call_files_sha256=None)
        assert set(meta["call_files_sha256"]) == set(J.call_files())
        with_meta("guard", guard={"identical": False})
        with_meta("deterministic", determinism={"deterministic_algorithms": True, "warnings": [{"message": "x"}]})
        with_meta("deterministic", determinism={"deterministic_algorithms": False, "warnings": []})
        with_meta("judge.jsonl differs", output={**meta["output"], "judge_file": {"sha256": "0" * 64}})
        (jd / "judge_meta.json").write_text(json.dumps(meta))
        assert r.judge_state(job, c) == (True, "complete")
        blob = (jd / "judge_detail.jsonl").read_bytes()
        (jd / "judge_detail.jsonl").write_bytes(blob + b"\n")
        assert r.judge_state(job, c) == (False, "judge_detail.jsonl differs from its metadata")
        (jd / "judge_detail.jsonl").write_bytes(blob)
        # the files themselves: a test set, the inputs, bench_config.py and each call file changed on disk
        changes = [t["root"] / ad.TEST_REL / "cdmg.jsonl", t["prompts"], t["fake"] / BENCH] + [
            t["fake"] / Path(k).name if k.startswith("scripts/") else t["root"] / k for k in J.call_files()]
        for f in changes:
            kept = f.read_bytes()
            f.write_bytes(kept + b"\n")
            assert not r.judge_state(job, c)[0], f
            f.write_bytes(kept)
        assert r.judge_state(job, c) == (True, "complete")
        saved_b, saved_v = json.loads(json.dumps(cfg.JUDGE_BATCH_SIZE)), dict(cfg.JUDGE_VARIANT)
        try:
            cfg.JUDGE_BATCH_SIZE[c]["verdict_first"] = 2
            assert r.judge_state(job, c) == (False, "made with other judge settings (batch_size)")
            cfg.JUDGE_BATCH_SIZE[c]["verdict_first"] = saved_b[c]["verdict_first"]
            cfg.JUDGE_VARIANT[c] = "reasoning"                      # another variant: another output directory
            assert r.judge_state(job, c) == (False, "no judge_meta.json")
        finally:
            cfg.JUDGE_BATCH_SIZE[c].update(saved_b[c])
            cfg.JUDGE_VARIANT.update(saved_v)
        assert r.judge_state(job, c) == (True, "complete")
        # the judge needs complete Level-1 scores, and Level 1 a complete generation
        meta1 = job.run_dir / "scores" / "level1.meta.json"
        kept = meta1.read_bytes()
        meta1.unlink()
        assert r.stage_complete(job, "judge_gemma4_12b") == (False, "Level-1 scores not complete (not scored)")
        meta1.write_bytes(kept)
        sm = job.run_dir / "generation" / "stage_meta.json"
        kept = sm.read_bytes()
        sm.unlink()
        assert r.stage_complete(job, "level1")[1].startswith("generation not complete")
        sm.write_bytes(kept)
        assert all(r.stage_complete(job, s)[0] for s in job.stages)


def test_copied_stages_count_as_complete():
    """The design of the GPU test (step 2.18, Part B) on CPU: the NLL, generation and margin directories of complete
    base jobs, copied to another output subfolder, count as complete for a queue that names that subfolder, so only
    Level 1 and the judges run; the Level-1 files equal those of the originals; the test manifest gets the lines."""
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True)
        qa = load(t, queue_file(t, [base_job(), base_job("olmo3")], name="qa"))          # smoke: up to Level 1
        assert runner(t, qa).run() == 0
        for job in qa.jobs:
            dest = t["runs"] / "qb" / job.model / "base"
            dest.mkdir(parents=True)
            for sub in ("nll", "generation", "margin"):
                shutil.copytree(job.run_dir / sub, dest / sub)
        test_manifest = "results/queues/qb/manifest_test.jsonl"
        qb = load(t, queue_file(t, [base_job(subdir="qb"), base_job("olmo3", subdir="qb")], name="qb",
                                judges=JUDGES2, manifest=test_manifest, backup=False))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qr.print_status(qb, t["queues"] / "qb", scripts_dir=t["fake"], root=t["root"])
        rows = [ln.split()[:2] for ln in buf.getvalue().splitlines() if ln.startswith("    ")]
        assert [s for s, state in rows if state == "COMPLETE"] == ["nll", "generation", "margin"] * 2, rows
        assert [s for s, state in rows if state == "not"] == LABEL * 2, rows
        n = len(calls(t))
        assert runner(t, qb).run() == 0
        assert stages_called(t, n) == LABEL * 2
        for a, b in zip(qa.jobs, qb.jobs):
            assert (a.run_dir / "scores" / "level1.jsonl").read_bytes() == (b.run_dir / "scores" / "level1.jsonl").read_bytes()
        lines = qr.manifest_lines(t["root"] / test_manifest)
        assert [x["run_dir"] for x in lines] == [f"results/runs/qb/{m}/base" for m in ("hybrid", "olmo3")]
        for ln, job in zip(lines, qb.jobs):
            assert ln["smoke"] and ln["sha256"]["level1_scores"] == cfg.sha256_file(job.run_dir / "scores" / "level1.jsonl")
            assert all(ln["judges"][c]["judge"] == cfg.sha256_file(judge_dir(job, c) / "judge.jsonl") for c in JUDGES2)
        assert [x["queue"] for x in qr.manifest_lines(t["manifest"])] == ["qa", "qa"], "the study manifest changed"


def test_judge_settings_are_those_judge_py_writes():
    """judge_settings (what the runner requires of a complete judge job) against the settings judge.py wrote in the
    judge jobs of step 2.17 Part E (metadata only), and against the source of judge.py."""
    assert qr.BENCH_CONFIG == BENCH == Path(cfg.__file__).name
    src = (SCRIPTS / "judge.py").read_text(encoding="utf-8")
    for c in cfg.JUDGES:
        for k in qr.judge_settings(c):
            assert f'"{k}":' in src, k
    metas = sorted(cfg.RUNS_DIR.glob("base_2_17/*/base/judge/*/verdict_first/judge_meta.json"))
    assert len(metas) == 4, "the four judge jobs of step 2.17 Part E are not on disk"
    for p in metas:
        m = json.loads(p.read_text(encoding="utf-8"))
        want = qr.judge_settings(m["candidate"])
        assert {k: m["settings"].get(k, "missing") for k in want} == want, p
        assert (m["status"], m["command"], m["variant"]) == ("complete", "run", cfg.JUDGE_VARIANT[m["candidate"]])


def test_old_manifest_lines_are_still_accepted():
    """The four lines of steps 2.15 and 2.17 have no Level-1 or judge field; the analysis reads them as before, and a
    line of the new form is appended after them without changing them."""
    raw = cfg.RUNS_MANIFEST.read_bytes()
    old = [json.loads(x) for x in raw.splitlines()[:4]]
    assert [x["line"] for x in old] == [1, 2, 3, 4]
    assert all(qr.LEVEL1_HASH_KEY not in x["sha256"] and qr.JUDGES_FIELD not in x for x in old)
    assert all(ad.queue_level1_hash(x) == (False, None) for x in old)
    raw4 = b"".join(raw.splitlines(keepends=True)[:4])
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        m = root / "results" / "manifest" / "runs.jsonl"
        m.parent.mkdir(parents=True)
        m.write_bytes(raw4)
        assert [x["live"] for x in ad.read_manifest(root)] == [True] * 4
        rec = {k: v for k, v in old[3].items() if k not in ("line", "supersedes")}
        rec.update(job="hybrid_base", queue="t", run_dir="results/runs/t/hybrid/base",
                   sha256={**old[3]["sha256"], qr.LEVEL1_HASH_KEY: "a" * 64},
                   judges={"qwen35_9b": {"variant": "verdict_first", "revision": cfg.JUDGES["qwen35_9b"].revision,
                                         "rubric_sha256": "b" * 64, "judge": "c" * 64, "judge_detail": "d" * 64}})
        assert qr.append_manifest(m, rec) == (5, True)
        assert m.read_bytes().startswith(raw4)
        lines = ad.read_manifest(root)
        assert len(lines) == 5 and all(x["live"] for x in lines) and lines[4]["supersedes"] is None
        assert ad.queue_level1_hash(lines[4]) == (True, "a" * 64)
        assert qr.append_manifest(m, rec) == (5, False)
    # the two lines of step 2.17 and the files of their runs: no new check refuses them (metadata and hashes only)
    tests = ad.TestMeta(cfg.ROOT / ad.TEST_REL)
    scorer = {"sha256": cfg.sha256_file(SCRIPTS / "score_level1.py")}
    inputs_sha = cfg.sha256_file(cfg.ROOT / ad.EVAL_INPUTS_REL)
    for ln in old[2:]:
        entry = {"key": ad.base_key(ln["model"]), "run_dir": cfg.ROOT / ln["run_dir"], "sha256": ln["sha256"],
                 "manifest": ln, "line": ln["line"]}
        assert ad.score_state(entry, scorer, inputs_sha, tests) == (True, "up to date"), ln["run_dir"]
        assert ad.read_judge_meta(entry)["candidate"] in cfg.JUDGES


# ── Machine record (roadmap 2.19) ────────────────────────────────────────────────────
ROCMINFO = """ROCk module is loaded, user alice, log in /home/alice/rocm.log
=====================
HSA System Attributes
=====================
Runtime Version:         1.99
Runtime Ext Version:     1.26
==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    Test CPU 3000
  Uuid:                    CPU-XX
  Marketing Name:          Test CPU 3000
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1030
  Uuid:                    GPU-0123456789abcdef
  Marketing Name:          Test Radeon 1
  Device Type:             GPU
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx1030
*** Done ***
"""
PROBE = {"packages": {"torch": "9.9+rocm1", "rocm": "1.2.3", "rocm-sdk-core": "1.2.3",
                      "rocm-sdk-device-gfx1030": "1.2.3", "rocm-sdk-device-gfx900": "1.2.3"}, "hip": "1.2.60850"}


def machine_fs(d: Path) -> Path:
    """The files read_machine reads, under a folder: one AMD GPU (card1), a display output of it, another card."""
    fs = Path(d) / "fs"
    files = {"proc/sys/kernel/osrelease": "9.9.9-test\n",
             "proc/cpuinfo": "processor\t: 0\nvendor_id\t: x\nmodel name\t: Test CPU 3000 @ 1GHz\nprocessor\t: 1\n"
                             "model name\t: Test CPU 3000 @ 1GHz\n",
             "proc/sys/kernel/hostname": "alice-desktop\n",
             "sys/class/drm/card0/device/vendor": "0x8086\n",
             "sys/class/drm/card1-DP-1/status": "connected\n",
             "sys/module/amdgpu/version": "6.1.2\n", "sys/module/amdgpu/srcversion": "ABCDEF0123\n"}
    files.update({f"sys/class/drm/card1/device/{k}": v for k, v in (
        ("vendor", "0x1002\n"), ("device", "0x73bf\n"), ("subsystem_vendor", "0x1462\n"),
        ("subsystem_device", "0x3952\n"), ("revision", "0xc0\n"), ("mem_info_vram_total", "17163091968\n"))})
    for name, text in files.items():
        (fs / name).parent.mkdir(parents=True, exist_ok=True)
        (fs / name).write_text(text)
    os.symlink("../../../bus/pci/drivers/amdgpu", fs / "sys/class/drm/card1/device/driver")
    return fs


def machine_run(rocminfo=ROCMINFO, probe=PROBE, seen: list | None = None):
    """The commands of read_machine: an output, or an exception to raise."""
    def run(argv):
        out = rocminfo if argv[-1] == "rocminfo" else probe
        if seen is not None:
            seen.append(argv[-1] if argv[-1] == "rocminfo" else "probe")
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else (
            f"conda: reading /home/alice/.condarc\n{qr.MACHINE_PROBE_TAG}{json.dumps(out)}\n")
    return run


ALICE = ("alice", "alice-desktop", "/home/alice")
MACHINE_WANT = {
    "kernel_release": "9.9.9-test", "cpu_model": "Test CPU 3000 @ 1GHz", "gpu_model": ["Test Radeon 1"],
    "gpu_isa": ["gfx1030"],
    "gpu_pci_ids": [{"vendor": "1002", "device": "73bf", "subsystem_vendor": "1462", "subsystem_device": "3952",
                     "revision": "c0"}],
    "gpu_vram_bytes": [17163091968], "gpu_driver": ["amdgpu"], "gpu_driver_version": "6.1.2",
    "gpu_driver_srcversion": "ABCDEF0123", "hsa_runtime_version": "1.99",
    "rocm_packages": {"rocm": "1.2.3", "rocm-sdk-core": "1.2.3", "rocm-sdk-device-*": "1.2.3",
                      "torch": "9.9+rocm1"},
    "torch_hip_version": "1.2.60850"}


def test_machine_every_value_present():
    with tempfile.TemporaryDirectory() as d:
        seen: list = []
        rec = qr.read_machine(machine_fs(Path(d)), machine_run(seen=seen), ALICE)
        assert qr.machine_values(rec) == MACHINE_WANT, qr.machine_values(rec)
        assert all(set(v) == {"value", "source"} and v["source"] for v in rec.values()), rec
        assert sorted(seen) == ["probe", "rocminfo"], "a command ran more than once"


def test_machine_values_that_cannot_be_read():
    """A value that cannot be read is null with a reason, the others stay, and nothing is raised."""
    def nulls(rec):
        assert all(v["reason"] for v in rec.values() if v["value"] is None)
        assert all("reason" not in v for v in rec.values() if v["value"] is not None)
        return {k for k, v in rec.items() if v["value"] is None}

    from_rocminfo = {"gpu_model", "gpu_isa", "hsa_runtime_version"}
    from_probe = {"rocm_packages", "torch_hip_version"}
    from_sysfs = {"gpu_pci_ids", "gpu_vram_bytes", "gpu_driver"}
    with tempfile.TemporaryDirectory() as d:
        fs = machine_fs(Path(d))
        os.unlink(fs / "sys/module/amdgpu/version")                     # a driver of the kernel tree
        rec = qr.read_machine(fs, machine_run(), ALICE)
        assert nulls(rec) == {"gpu_driver_version"} and rec["gpu_driver_version"]["reason"] == "the file does not exist"
        rec = qr.read_machine(fs, machine_run(rocminfo=qr.Unreadable("the command ended with exit code 1")), ALICE)
        assert nulls(rec) == {"gpu_driver_version"} | from_rocminfo, nulls(rec)
        assert rec["gpu_model"]["reason"] == "the command ended with exit code 1"
        assert rec["rocm_packages"]["value"] == MACHINE_WANT["rocm_packages"], "the packages depend on rocminfo"
        two = dict(PROBE, packages={**PROBE["packages"], "rocm-sdk-device-gfx900": "1.2.4"})
        assert qr.read_machine(fs, machine_run(probe=two), ALICE)["rocm_packages"]["value"]["rocm-sdk-device-*"] == "1.2.3, 1.2.4"
        for bad in ("", "Agent 1\n  Name: x\n  Device Type: CPU\n"):      # no GPU, no runtime version
            assert nulls(qr.read_machine(fs, machine_run(rocminfo=bad), ALICE)) == {"gpu_driver_version"} | from_rocminfo
        for bad in ("no result", f"{qr.MACHINE_PROBE_TAG}{{broken", f"{qr.MACHINE_PROBE_TAG}[1]",
                    {"packages": {}, "hip": None}):
            rec = qr.read_machine(fs, machine_run(probe=bad), ALICE)
            assert nulls(rec) == {"gpu_driver_version"} | from_probe, (bad, nulls(rec))
        os.unlink(fs / "sys/class/drm/card1/device/subsystem_vendor")    # one id of several
        rec = qr.read_machine(fs, machine_run(), ALICE)
        assert rec["gpu_pci_ids"]["value"][0]["subsystem_vendor"] is None and rec["gpu_pci_ids"]["value"][0]["device"] == "73bf"
        shutil.rmtree(fs)                                               # nothing at all
        rec = qr.read_machine(fs, machine_run(OSError("x"), OSError("x")), ALICE)
        assert nulls(rec) == set(MACHINE_WANT) >= from_sysfs, nulls(rec)
    # the real command runner: a missing command, a failing one, one that does not end
    for argv, fragment in ((["/nonexistent/x"], "cannot be started (FileNotFoundError)"),
                           ([sys.executable, "-c", "import sys; print('/home/alice', file=sys.stderr); sys.exit(3)"],
                            "exit code 3")):
        try:
            qr.run_text(argv)
        except qr.Unreadable as e:
            assert fragment in str(e) and "alice" not in str(e) and "nonexistent" not in str(e), e
        else:
            raise AssertionError(argv)
    old, qr.MACHINE_TIMEOUT_S = qr.MACHINE_TIMEOUT_S, 1
    try:
        qr.run_text([sys.executable, "-c", "import time; time.sleep(30)"])
    except qr.Unreadable as e:
        assert "did not end within 1 s" in str(e)
    else:
        raise AssertionError("no time limit")
    finally:
        qr.MACHINE_TIMEOUT_S = old


def test_machine_record_holds_no_personal_data():
    """A user name, a host name and a home path planted in every stubbed output: beside the values they are never
    copied; inside a value, the value is not recorded."""
    with tempfile.TemporaryDirectory() as d:
        fs = machine_fs(Path(d))                                  # rocminfo, conda and the hostname file name alice
        clean = json.dumps(qr.read_machine(fs, machine_run(), ALICE))
        assert "alice" not in clean.lower() and "/home" not in clean and "GPU-0123" not in clean, clean
        (fs / "proc/sys/kernel/osrelease").write_text("9.9.9-alice-desktop\n")
        (fs / "proc/cpuinfo").write_text("model name : CPU of Alice\n")
        (fs / "sys/module/amdgpu/version").write_text("built in /home/bob/src\n")
        os.unlink(fs / "sys/class/drm/card1/device/driver")
        os.symlink("/home/alice/drivers/alice", fs / "sys/class/drm/card1/device/driver")
        rec = qr.read_machine(fs, machine_run(ROCMINFO.replace("Test Radeon 1", "/home/alice/gpu").replace("1.99", "alice"),
                                              {**PROBE, "packages": {"rocm": "1.0+alice"}, "hip": "/Users/alice/hip"}), ALICE)
        text = json.dumps(rec)
        assert not any(x in text.lower() for x in ("alice", "bob", "/home/", "/users/")), text
        gone = {k for k, v in rec.items() if v["value"] is None}
        assert gone == {"kernel_release", "cpu_model", "gpu_driver_version", "gpu_driver", "gpu_model",
                        "hsa_runtime_version", "rocm_packages", "torch_hip_version"}, gone
        assert all("not recorded" in rec[k]["reason"] for k in gone)
    # the names looked for on this machine, and the real record of this machine (no GPU memory is used)
    names = qr.private_names()
    assert str(Path.home()) in names and all(names)
    assert not qr.is_private(["Intel(R) Core(TM) w/ Graphics", {"a": 1, "b": None}], ("al", "gra"))
    real = qr.read_machine()
    assert not qr.is_private(qr.machine_values(real), names) and not qr.is_private(
        [v["source"] for v in real.values()] + [v.get("reason") for v in real.values()], names)


def test_machine_in_manifest_and_file():
    """Read once per job, before its first GPU stage; the same entries in the file next to the run directory and in
    the manifest line; not read by a restart that runs nothing; the CPU stage is not listed."""
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), labelled=True, plan={"olmo3/s901_5k_a1_p1_NEAR:train": ["crash"]})
        reads: list = []

        def machine():
            reads.append(len(calls(t)))
            return fake_machine()

        qpath = queue_file(t, [run_job(t), base_job()], judges=JUDGES2)
        q = load(t, qpath)
        assert runner(t, q, machine=machine).run() == 0
        assert len(reads) == 2 and reads[0] == 0, "one reading per job, the first before any stage"
        lines = qr.manifest_lines(t["manifest"])
        for ln, job in zip(lines, q.jobs):
            path = job.run_dir.parent / f"{job.run_dir.name}.machine.json"
            assert qr.machine_path(job.run_dir) == path and json.loads(path.read_text())["machines"] == ln["machine"]
            (entry,) = ln["machine"]
            assert entry["record"] == fake_machine() and entry["first_read_utc"] <= entry["last_read_utc"]
            by_time = list(json.loads(path.read_text())["machines"][0]["stages"])    # the manifest sorts the keys
            assert by_time == [s for s in job.stages if s != "level1"], by_time
        blob = [qr.machine_path(j.run_dir).read_bytes() for j in q.jobs]
        assert runner(t, load(t, qpath), machine=machine).run() == 0
        assert len(reads) == 2 and len(qr.manifest_lines(t["manifest"])) == 2
        assert [qr.machine_path(j.run_dir).read_bytes() for j in q.jobs] == blob
        # a reading of nulls does not fail the job, and a file that is not a machine file is kept aside
        qr.machine_path(q.jobs[1].run_dir).write_text("{broken")
        shutil.rmtree(q.jobs[1].run_dir / "nll")
        null = nothing_read()
        assert runner(t, load(t, qpath), machine=lambda: null).run() == 0
        (entry,) = qr.machine_entries(q.jobs[1].run_dir)
        assert entry["record"] == null and list(entry["stages"]) == ["nll"] and entry["not_read"] == {"nll": list(null)}
        assert len(list(q.jobs[1].run_dir.parent.glob("base.machine.json.unreadable-*"))) == 1


def test_machine_of_a_resumed_job():
    """A job interrupted in training (whose restart moves the run directory aside) and again in a later stage, resumed
    on another machine: both records are kept, each with the stages launched on it."""
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:train": ["crash", "crash"],
                                    "olmo3/s901_5k_a1_p1_NEAR:nll": ["crash", "crash"]})
        qpath = queue_file(t, [run_job(t)])
        a, b = fake_machine(), fake_machine(kernel_release="2.0-test")
        run_dir = load(t, qpath).jobs[0].run_dir
        assert runner(t, load(t, qpath), machine=lambda: a).run() == 1                  # training failed twice
        assert [list(e["stages"]) for e in qr.machine_entries(run_dir)] == [["train"]]
        assert runner(t, load(t, qpath), machine=lambda: a).run() == 1                  # trained; NLL failed twice
        assert [list(e["stages"]) for e in qr.machine_entries(run_dir)] == [["train", "nll"]], "the same machine: one entry"
        assert runner(t, load(t, qpath), machine=lambda: b).run() == 0
        (ln,) = qr.manifest_lines(t["manifest"])
        assert [e["record"] for e in ln["machine"]] == [a, b]
        assert ln["machine"] == qr.machine_entries(run_dir)
        assert [list(e["stages"]) for e in qr.machine_entries(run_dir)] == [["train", "nll"], ["nll", "generation", "margin"]]
        assert "runs on another machine" in (t["queues"] / "q" / "queue.log").read_text()
        # the first machine again: its entry is used again, no third one
        shutil.rmtree(run_dir / "margin")
        assert runner(t, load(t, qpath), machine=lambda: a).run() == 0
        assert [list(e["stages"]) for e in qr.machine_entries(run_dir)] == [["train", "nll", "margin"], ["nll", "generation", "margin"]]
        assert len(qr.manifest_lines(t["manifest"])) == 1, "identical outputs add no line"


MACHINE_FAULTS = ("not utf-8", "a directory", "not writable", "not readable", "reader fails")


def queue_with_a_machine_fault(case: str) -> None:
    """One run job whose machine record meets a fault: every stage runs, the queue finishes, the error is logged."""
    write = qr.tr.write_json_atomic

    def refuse_machine_file(path, obj):
        if str(path).endswith(qr.MACHINE_SUFFIX):
            raise PermissionError(13, "Permission denied")
        return write(path, obj)

    def broken():
        raise ValueError("a fault of the reader")

    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        qpath = queue_file(t, [run_job(t)])
        q = load(t, qpath)
        path = q.jobs[0].run_dir.parent / f"{q.jobs[0].run_dir.name}.machine.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if case == "not utf-8":
            path.write_bytes(b'{"machines": ["\xff\xfe"]}')
        elif case == "a directory":
            (path / "x").mkdir(parents=True)
        elif case == "not readable":
            path.write_text('{"machines": []}')
            path.chmod(0)
        qr.tr.write_json_atomic = refuse_machine_file if case == "not writable" else write
        try:
            assert runner(t, q, machine=broken if case == "reader fails" else fake_machine).run() == 0, case
        finally:
            qr.tr.write_json_atomic = write
        assert json.loads((t["queues"] / "q" / "status.json").read_text())["state"] == "finished", case
        (ln,) = qr.manifest_lines(t["manifest"])
        log = (t["queues"] / "q" / "queue.log").read_text()
        if case == "reader fails":
            assert ln["machine"] == [] and "a fault of the reader" in log and not path.exists()
            return
        (entry,) = ln["machine"]
        assert entry["record"] == fake_machine() and set(entry["stages"]) == {"train", "nll", "generation", "margin"}, case
        if case == "not writable":
            assert "PermissionError" in log and "launched all the same" in log and not path.exists()
        else:
            assert json.loads(path.read_text())["machines"] == ln["machine"] and "could not be read as one" in log
            assert len(list(path.parent.glob("*.machine.json.unreadable-*"))) == 1


def test_machine_record_never_stops_the_queue():
    """Decisions batch 51, 4a: the machine file is not UTF-8, cannot be written or cannot be read, or the reading itself
    fails: every stage runs, the queue ends as finished, the error is in queue.log and the manifest line holds what is
    known. A signal still interrupts."""
    for case in MACHINE_FAULTS:
        queue_with_a_machine_fault(case)

    def signalled():
        raise qr.Interrupted("SIGTERM")

    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d))
        q = load(t, queue_file(t, [run_job(t)]))
        try:
            runner(t, q, machine=signalled).record_machine(q.jobs[0], "train")
        except qr.Interrupted:
            pass
        else:
            raise AssertionError("a signal during the reading was lost")


def test_machine_value_not_read_is_not_another_machine():
    """Decisions batch 51, 4b: a null is unknown. A resumed job whose GPU could not be read keeps one entry, the null is
    read again at the next GPU stage, and a null of the entry is filled by a later reading."""
    full, no_gpu = fake_machine(), nothing_read("gpu_model")
    reads: list = []

    def machine(*records):
        """The records in this order, the last one again and again."""
        left = list(records)

        def read():
            reads.append(1)
            return left.pop(0) if len(left) > 1 else left[0]
        return read

    # the first launch reads everything, the resumed job cannot read the GPU
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:nll": ["crash", "crash"]})
        qpath = queue_file(t, [run_job(t)])
        run_dir = load(t, qpath).jobs[0].run_dir
        assert runner(t, load(t, qpath), machine=machine(full)).run() == 1         # train; NLL failed twice
        assert runner(t, load(t, qpath), machine=machine(no_gpu)).run() == 0
        assert len(qr.machine_entries(run_dir)) == 1, "a value that was not read counts as another machine"
    # the other way round
    with tempfile.TemporaryDirectory() as d:
        t = make_env(Path(d), plan={"olmo3/s901_5k_a1_p1_NEAR:nll": ["crash", "crash"]})
        qpath = queue_file(t, [run_job(t)])
        run_dir = load(t, qpath).jobs[0].run_dir
        assert runner(t, load(t, qpath), machine=machine(no_gpu)).run() == 1       # train; NLL failed twice
        (entry,) = qr.machine_entries(run_dir)
        assert entry["record"] == no_gpu
        assert entry["not_read"] == {"train": ["gpu_model"], "nll": ["gpu_model"]}
        reads.clear()
        # resumed: NLL without the GPU, generation with it (the null is filled), margin without another reading
        assert runner(t, load(t, qpath), machine=machine(no_gpu, full)).run() == 0
        assert len(reads) == 2, "a null is read again at the next stage, a full record is not"
        assert len(qr.machine_entries(run_dir)) == 1, "a value that was not read counts as another machine"
        (entry,) = qr.machine_entries(run_dir)
        assert entry["record"] == full and set(entry["stages"]) == {"train", "nll", "generation", "margin"}
        assert entry["not_read"] == {"train": ["gpu_model"], "nll": ["gpu_model"]}, "the stages without a reading"
        assert qr.manifest_lines(t["manifest"])[0]["machine"] == [entry]
        # the other way round: a full entry, then a resumed job that cannot read the GPU
        shutil.rmtree(run_dir / "margin")
        assert runner(t, load(t, qpath), machine=machine(no_gpu)).run() == 0
        (entry,) = qr.machine_entries(run_dir)
        assert entry["record"] == full and entry["not_read"]["margin"] == ["gpu_model"]
        assert "another machine" not in (t["queues"] / "q" / "queue.log").read_text()
        # a known value that differs is another machine, whatever else is null
        shutil.rmtree(run_dir / "margin")
        other = {**no_gpu, "kernel_release": {"value": "2.0-test", "source": "stub"}}
        assert runner(t, load(t, qpath), machine=machine(other)).run() == 0
        assert [e["record"] for e in qr.machine_entries(run_dir)] == [full, other]
    ids = {"vendor": "1002", "device": "73bf"}
    assert qr.same_value([ids], [dict(ids, device=None)]) and not qr.same_value([ids], [dict(ids, device="73a5")])
    assert not qr.same_value(["a"], ["a", "b"]) and not qr.same_value({"rocm": "1"}, {"rocm": "1", "torch": "2"})
    assert qr.fill_value([dict(ids, device=None)], [ids]) == [ids]


def test_manifest_readers_accept_the_machine_field():
    """The four old lines have no `machine` field, a new line has it: analysis_data reads both, and its two checks of
    a line give the same result with and without the field."""
    raw4 = b"".join(cfg.RUNS_MANIFEST.read_bytes().splitlines(keepends=True)[:4])
    old = [json.loads(x) for x in raw4.splitlines()]
    assert all(qr.MACHINE_FIELD not in x for x in old)
    entries = [{"first_read_utc": "t", "last_read_utc": "t", "stages": {"nll": "t"}, "record": fake_machine()}]
    inputs = ad.current_inputs(cfg.ROOT)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        m = root / "results" / "manifest" / "runs.jsonl"
        m.parent.mkdir(parents=True)
        m.write_bytes(raw4)
        rec = {k: v for k, v in old[3].items() if k not in ("line", "supersedes")}
        rec.update(run_dir="results/runs/t/hybrid/base", queue="t", machine=entries)
        assert qr.append_manifest(m, rec) == (5, True) and m.read_bytes().startswith(raw4)
        lines = ad.read_manifest(root)
        assert len(lines) == 5 and all(x["live"] for x in lines) and lines[4]["machine"] == entries
        assert [ad.manifest_line_checks(x, inputs)["ok"] for x in lines] == [False, False, True, True, True]
        assert ad.manifest_line_checks(lines[4], inputs) == ad.manifest_line_checks(lines[3], inputs)
        table = ad.build_run_table(root, {"plan": "t", "mode": "base", "run_subdirs": ["t"], "models": ["hybrid"]},
                                   verify_files=False)
        assert table[ad.base_key("hybrid")]["line"] == 5
        assert qr.append_manifest(m, {**rec, "machine": []}) == (5, False), "another machine alone adds no line"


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
