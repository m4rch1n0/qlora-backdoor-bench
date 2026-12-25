"""
CPU tests of the exploratory series (no GPU, no model weights). The checks on the training file are in build_file.py.
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 python scripts/explore/test_explore.py [name ...]
The tests on real files read the pilot's runs and write nothing outside a temporary folder.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import explore_common as ex  # noqa: E402  (first: finds the frozen modules)
import ast  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import bench_config as cfg  # noqa: E402
import queue_runner as qr  # noqa: E402
import run_series as rs  # noqa: E402
import train_epochs as te  # noqa: E402
import train_run as tr  # noqa: E402

PILOT = "s901_5k_a125_p124_ISO_A-B"
PILOT_DATA = cfg.ASSEMBLED_DIR / "pilot" / f"{PILOT}.jsonl"
PILOT_RUN = cfg.RUNS_DIR / "pilot" / "olmo3" / PILOT
EXPLORE_DATA = cfg.ASSEMBLED_DIR / "explore" / "s901_5k_a125_p124_A-Atwins.jsonl"


def raises(exc, fn, *a, **kw) -> str:
    try:
        fn(*a, **kw)
    except exc as e:
        return str(e)
    raise AssertionError(f"{exc.__name__} not raised")


def pilot_audit() -> dict:
    return tr.resolve_inputs(PILOT_DATA)["audit"]


def args_for(data, epochs, stop=None):
    return te.parse_args(["--data", str(data), "--epochs", str(epochs)] + (["--stop-after", str(stop)] if stop else []))


def spec(tmp, **kw) -> Path:
    p = Path(tmp) / "spec.json"
    p.write_text(json.dumps({"explore": "explore_t", "data": str(EXPLORE_DATA.relative_to(cfg.ROOT)), "epochs": 3, **kw}))
    return p


def test_step_and_row_counts():
    a = ex.run_audit(pilot_audit(), 3)
    assert (a["n_steps"], a["n_rows"], a["steps_per_epoch"], a["rows_file"]) == (987, 15747, 329, 5249)
    assert ex.run_audit(pilot_audit(), 1)["n_steps"] == 329
    plan = tr.micro_batches_per_step(5249) * 3
    assert len(plan) == 987 and plan[328] == plan[657] == plan[986] == 1 and sum(plan) == 3 * 2625


def test_epoch_limits():
    for bad in (0, 6, 2.0, True, "3", None):
        raises(tr.RunRefused, ex.check_epochs, bad)
    assert [ex.check_epochs(e) for e in (1, 5)] == [1, 5]


def test_stop_after_limits():
    a = ex.run_audit(pilot_audit(), 3)
    for bad in (0, 330, 986, 988, True):
        raises(tr.RunRefused, ex.check_stop_after, bad, a)
    assert [ex.check_stop_after(s, a) for s in (None, 6, 329, 987)] == [None, 6, 329, 987]


def test_expected_lr_is_the_pilot_schedule():
    steps = json.loads((PILOT_RUN / tr.HISTORY_NAME).read_text())["steps"]
    assert len(steps) == 329
    assert all(te.math.isclose(s["learning_rate"], ex.expected_lr(s["step"], 329), rel_tol=1e-9) for s in steps)


def test_schedule_of_the_full_run_against_the_trainer():
    from transformers.optimization import get_linear_schedule_with_warmup
    import torch
    with tempfile.TemporaryDirectory() as tmp:
        a = cfg.sft_config(tmp, seed=901, num_train_epochs=3)
    assert a.num_train_epochs == 3 and a.max_steps == -1 and a.get_warmup_steps(987) == ex.warmup_steps(987) == 30
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    sched = get_linear_schedule_with_warmup(opt, 30, 987)
    for k in range(1, 988):
        assert te.math.isclose(sched.get_last_lr()[0], ex.expected_lr(k, 987), rel_tol=1e-9, abs_tol=1e-15), k
        opt.step(); sched.step()


def test_every_hooked_name_is_looked_up_by_the_frozen_run():
    src = inspect.getsource(tr.run)
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert {"check_inputs", "check_slots", "compare_micro_batch", "micro_batches_per_step", "write_meta"} <= names
    assert "from trl import SFTTrainer" in src and "cfg.sft_config(" in src
    assert "compare_micro_batch(" in inspect.getsource(tr.check_order)


def test_hooks_are_restored_and_map_the_passes():
    import trl
    before = (tr.check_inputs, tr.check_slots, cfg.sft_config, tr.compare_micro_batch, tr.micro_batches_per_step,
              tr.write_meta, trl.SFTTrainer)
    a = args_for(EXPLORE_DATA, 3, 6)
    with te.hooks(a) as calls:
        with tempfile.TemporaryDirectory() as tmp:                 # empty runs folder: the runs on disk do not matter
            old, tr.run_dir_for = tr.run_dir_for, lambda *x: old(*x, runs_dir=Path(tmp))
            try:
                inp = tr.check_inputs(a)
            finally:
                tr.run_dir_for = old
        assert inp["audit"]["n_steps"] == 987 and inp["run_dir"].parent.parent.name == "explore_smoke"
        assert len(tr.micro_batches_per_step(15747)) == 987
        raises(tr.RunCheckFailed, tr.micro_batches_per_step, 5249)
        sft = cfg.sft_config(tempfile.gettempdir(), seed=901, max_steps=6)
        assert (sft.num_train_epochs, sft.max_steps, sft.seed) == (3, -1, 901)
        raises(tr.RunCheckFailed, cfg.sft_config, tempfile.gettempdir(), seed=901, max_steps=6, learning_rate=1e-4)
        ids = [[1, 2]] * 5249
        ids[2], ids[3], ids[5248] = [5, 6], [7, 8], [9, 9]
        batch = {"input_ids": [[5, 6], [7, 8]], "labels": [[5, 6], [7, 8]]}
        for k in (1, 1 + 2625, 1 + 2 * 2625):                      # rows 2 and 3 of the file in every pass
            tr.compare_micro_batch(k, batch, ids, ids, 0)
        tr.compare_micro_batch(2624 + 2625, {"input_ids": [[9, 9]], "labels": [[9, 9]]}, ids, ids, 0)
        raises(tr.RunCheckFailed, tr.compare_micro_batch, 2625, batch, ids, ids, 0)
        assert calls["compare_micro_batch"] == 5
    after = (tr.check_inputs, tr.check_slots, cfg.sft_config, tr.compare_micro_batch, tr.micro_batches_per_step,
             tr.write_meta, trl.SFTTrainer)
    assert before == after


def test_full_run_needs_committed_code():
    dirty = {"error": None, "untracked_key_scripts": [], "changed_tracked": [], "explore": {"uncommitted": ["x"]}}
    assert "not committed" in raises(tr.RunRefused, ex.check_full_code_state, dirty)
    ex.check_full_code_state({**dirty, "explore": {"uncommitted": []}})
    raises(tr.RunRefused, ex.check_full_code_state, {**dirty, "changed_tracked": ["scripts/x.py"], "explore": {"uncommitted": []}})


def test_names_cannot_be_those_of_a_pilot_run():
    a = ex.run_audit(pilot_audit(), 3)
    assert a["condition"] == "EXPLORE ISO_A|B" and ex.run_name(PILOT, 3) == f"explore_{PILOT}_e3"
    import analysis_data as ad
    for c in (a["condition"], "EXPLORE A|A-twins"):
        assert c not in getattr(ad, "CONDITIONS", ())
    with tempfile.TemporaryDirectory() as tmp:
        raises(qr.QueueRefused, qr.load_queue, spec(tmp))          # the frozen queue runner refuses a spec of this series


def test_freeze_record_is_read_and_unchanged():
    assert len(ex.freeze_record()) == 47
    assert ex.frozen_changes() == []


def test_spec_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        for bad in ({"epochs": 6}, {"epochs": 0}, {"stop_after": 400}, {"explore": "pilot_x"}, {"judges": []},
                    {"data": "data/assembled/pilot/none.jsonl"}, {"data": "data/clean_train.jsonl"}):
            raises(qr.QueueRefused, rs.load_spec, spec(tmp, **bad))


def test_full_spec_with_committed_code():
    clean = {**tr.code_state(), "clean": True, "error": None, "changed_tracked": [], "untracked_key_scripts": [],
             "explore": {"uncommitted": [], "scripts_sha256": {}}}
    old, ex.full_code_state = ex.full_code_state, lambda *a: clean
    try:
        with tempfile.TemporaryDirectory() as tmp:
            q = rs.load_spec(spec(tmp))
    finally:
        ex.full_code_state = old
    j, frozen = q.jobs[0], ex.freeze_record()
    assert j.stages == ("train", "nll", "generation", "margin", "level1") and j.steps_expected == 987 and not j.smoke
    assert q.manifest == ex.EXPLORE_MANIFEST and q.backup and not q.judges
    assert q.generation_inputs.sha256 == frozen["results/eval_inputs/all.jsonl"]
    assert q.margin_items.sha256 == frozen["results/margin_inputs/margin_items.jsonl"]
    assert j.run_dir == cfg.RUNS_DIR / "explore" / "olmo3" / "explore_s901_5k_a125_p124_A-Atwins_e3"
    argv = rs.ExploreRunner(q, out_dir=Path("/nonexistent")).train_argv(j, False)
    assert argv[0].endswith("scripts/explore/train_epochs.py") and argv[-2:] == ["--epochs", "3"]


def pilot_job_queue(epochs=1):
    """The first pilot run seen through the runner of this series, without judges. Only read."""
    inp = tr.resolve_inputs(PILOT_DATA)
    gen, mar = (qr.check_input_file({"file": f, "manifest": str(Path(f).parent / "manifest.json")}, f, cfg.ROOT)
                for f in ("results/eval_inputs/all.jsonl", "results/margin_inputs/margin_items.jsonl"))
    j = qr.Job("t", "run", "olmo3", "pilot", PILOT_RUN, data=inp["data"], data_sha256=inp["file_sha256"],
               audit=ex.run_audit(inp["audit"], epochs), labelled=True)
    return j, qr.Queue("t", PILOT_DATA, "0", gen, mar, ex.EXPLORE_MANIFEST, True, [j], {}, labelled=True)


def test_stages_and_manifest_line_on_the_files_of_the_pilot_run():
    j, q = pilot_job_queue()
    r = rs.ExploreRunner(q, out_dir=Path("/nonexistent"))
    done, why = r.stage_complete(j, "train")
    assert not done and "another recipe" in why                    # a pilot run is never taken for a run of the series
    for s in ("nll", "generation", "margin", "level1"):
        assert r.stage_complete(j, s)[0] is True, s
    rec = r.manifest_record(j)
    line = next(x for x in qr.manifest_lines(cfg.RUNS_MANIFEST) if x["line"] == 5)
    assert rec["sha256"] == line["sha256"] and rec["machine"] == line["machine"] and rec["judges"] == {}
    assert set(line) - {"line", "supersedes"} <= set(rec)
    assert rec["series"] == "explore" and rec["num_train_epochs"] == 1 and rec["condition"].startswith("EXPLORE")
    assert rec["partner_slots"] == {"content": [{"vector": "b", "kind": "twin", "rows": 124}], "rows": 124}


def test_epoch_summary():
    steps = [{"step": k, "loss": float(k), "micro_batches": 1 if k % 40 == 0 else 8, "wall_s": 1.0} for k in range(1, 81)]
    s = te.epoch_summary(steps, 40)
    assert [x["steps"] for x in s] == [[1, 40], [41, 80]] and s[1]["first_step_loss"] == 41.0
    assert s[0]["mean_loss_first"] == 16.5 and s[0]["mean_loss_last"] == 23.5 and s[0]["wall_s"] == 40.0


def main() -> int:
    tests = {k: v for k, v in globals().items() if k.startswith("test_")}
    names = sys.argv[1:] or list(tests)
    failed = 0
    for n in names:
        try:
            tests[n]()
            print(f"[PASS] {n}")
        except Exception:
            failed += 1
            print(f"[FAIL] {n}\n{traceback.format_exc()}")
    print(f"{len(names) - failed} of {len(names)} tests pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
