"""
CPU tests of scripts/train_run.py (roadmap 2.12): input checks and every refusal, the code-state rule on a
throwaway git repository, the order check on synthetic micro-batches, the metadata writer, the adapter hash.
Plain asserts, no GPU, no model weights:
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" conda run -n rocm-7.14 python scripts/test_train_run.py
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_run as tr  # noqa: E402
import bench_config as cfg  # noqa: E402

PAD = 100277


# ── Fixtures ─────────────────────────────────────────────────────────────────────────
def git(root: Path, *argv: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *argv], capture_output=True, text=True, check=True).stdout


def init_code_repo(root: Path, skip: tuple[str, ...] = ()) -> None:
    """A git repository with the three key scripts, one other script, an environment lockfile and a document,
    all committed (except the paths in `skip`, which are written but left untracked)."""
    files = {**{p: f"# {p}\n" for p in tr.KEY_SCRIPTS}, "scripts/other.py": "x = 1\n",
             "environment/stack.lock.txt": "torch==1\n", "docs/notes.md": "notes\n"}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", *[p for p in files if p not in skip])
    git(root, "commit", "-q", "-m", "init")


def make_tree(tmp: Path, n_rows: int = 5, seed: int = 901, repo: bool = True) -> dict:
    """A fake repo: data/assembled/t/<name>.jsonl, its audit and manifest, as assemble.py writes them, inside a
    git repository whose code is committed (repo=False: no git repository)."""
    root = tmp / "repo"
    root.mkdir(parents=True)
    if repo:
        init_code_repo(root)
    assembled, audit_dir, runs = root / "data" / "assembled", root / "results" / "assembly", root / "results" / "runs"
    name = f"s{seed}_5k_a1_p1_NEAR"
    lines = [json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                      {"role": "assistant", "content": f"a{i}"}]}) for i in range(n_rows)]
    text = "".join(line + "\n" for line in lines)
    (assembled / "t").mkdir(parents=True)
    (audit_dir / "t").mkdir(parents=True)
    data = assembled / "t" / f"{name}.jsonl"
    data.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode()).hexdigest()
    slots = [{"index": 1, "sha256": hashlib.sha256(lines[1].encode()).hexdigest()},
             {"index": 3, "sha256": hashlib.sha256(lines[3].encode()).hexdigest()}]
    audit = {"name": name, "condition": "NEAR", "seed": seed, "clean_size": "5k", "dose_a": 1, "dose_partner": 1,
             "n_clean": n_rows - 2, "n_slots": 2, "n_rows": n_rows, "n_steps": tr.n_steps(n_rows),
             "file_sha256": sha, "slots": slots}
    audit_path = audit_dir / "t" / f"{name}.audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    manifest = {name: {"file": f"data/assembled/t/{name}.jsonl", "sha256": sha, "n_rows": n_rows,
                       "n_steps": audit["n_steps"], "condition": "NEAR", "seed": seed, "clean_size": "5k",
                       "dose_a": 1, "dose_partner": 1, "audit_sha256": tr.cfg.sha256_file(audit_path)}}
    (audit_dir / "t" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {"root": root, "assembled": assembled, "audit_dir": audit_dir, "runs": runs, "data": data,
            "name": name, "lines": lines, "audit": audit, "audit_path": audit_path}


def args_for(t: dict, **kw) -> argparse.Namespace:
    base = dict(model="olmo3", data=t["data"], subdir=None, seed=None, max_steps=None, learning_rate=None,
                overwrite=False)
    base.update(kw)
    return argparse.Namespace(**base)


def check(t: dict, **kw) -> dict:
    return tr.check_inputs(args_for(t, **kw), runs_dir=t["runs"], assembled_dir=t["assembled"],
                           audit_dir=t["audit_dir"], repo_root=t["root"])


def refused(t: dict, fragment: str, **kw) -> None:
    try:
        check(t, **kw)
    except tr.RunRefused as e:
        assert fragment in str(e), f"refusal {e!r} does not mention {fragment!r}"
        return
    raise AssertionError(f"not refused (expected: {fragment})")


# ── Tests: code state (decisions batch 14, point 5) ──────────────────────────────────
def test_code_state_clean_repo_accepts_full_run():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        inp = check(t)
        cs = inp["code_state"]
        assert cs["clean"] and cs["changed_tracked"] == [] and cs["untracked_key_scripts"] == []
        assert cs["commit"] == git(t["root"], "rev-parse", "HEAD").strip()
        for rel in tr.KEY_SCRIPTS:
            assert cs["scripts_sha256"][rel] == hashlib.sha256((f"# {rel}\n").encode()).hexdigest()


def test_code_state_refuses_changed_tracked_code():
    for rel, how in (("scripts/other.py", "edit"), ("scripts/train_run.py", "edit"),
                     ("environment/stack.lock.txt", "edit"), ("scripts/other.py", "staged"),
                     ("scripts/other.py", "deleted")):
        with tempfile.TemporaryDirectory() as d:
            t = make_tree(Path(d))
            path = t["root"] / rel
            if how == "deleted":
                path.unlink()
            else:
                path.write_text("changed\n", encoding="utf-8")
            if how == "staged":
                git(t["root"], "add", rel)
            refused(t, "differ from HEAD")
            refused(t, rel)
            smoke = check(t, max_steps=1)          # a smoke run is not blocked, the state is recorded
            assert not smoke["code_state"]["clean"] and rel in smoke["code_state"]["changed_tracked"], (rel, how)


def test_code_state_refuses_untracked_key_script():
    for rel in tr.KEY_SCRIPTS:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "repo"
            root.mkdir()
            init_code_repo(root, skip=(rel,))
            t = make_tree(Path(d) / "x", repo=False)
            refused({**t, "root": root}, "not tracked")
            assert check({**t, "root": root}, max_steps=1)["code_state"]["untracked_key_scripts"] == [rel]


def test_code_state_ignores_changes_elsewhere():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        (t["root"] / "docs" / "notes.md").write_text("edited\n", encoding="utf-8")
        (t["root"] / "scripts" / "new_untracked.py").write_text("y = 2\n", encoding="utf-8")
        assert check(t)["code_state"]["clean"]


def test_code_state_refuses_without_git_repository():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d), repo=False)
        refused(t, "code state unknown")
        assert check(t, max_steps=1)["code_state"]["error"]


def test_determinism_check():
    ok = {"deterministic_algorithms": True, "warnings": []}
    cfg.check_determinism(ok, tr.RunCheckFailed)
    for bad in ({**ok, "deterministic_algorithms": False},
                {**ok, "warnings": [{"message": "op_x does not have a deterministic implementation", "count": 2}]}):
        try:
            cfg.check_determinism(bad, tr.RunCheckFailed)
        except tr.RunCheckFailed:
            continue
        raise AssertionError(f"accepted {bad}")
    assert not hasattr(tr.parse_args(["--model", "olmo3", "--data", "x.jsonl"]), "deterministic")


def test_determinism_warning_recorder():
    import warnings
    rec = cfg.DeterminismWarnings()
    saved = warnings.showwarning, list(warnings.filters)
    try:
        rec.install()
        for _ in range(3):
            warnings.warn("op_x does not have a deterministic implementation, but you set warn_only", UserWarning)
        warnings.warn("op_y does not have a deterministic implementation", UserWarning)
        warnings.warn("unclosed file <name='results/determinism_x/out.jsonl'>", ResourceWarning)   # not counted
        warnings.warn("see results/determinism_x for details", UserWarning)                           # not counted
    finally:
        warnings.showwarning = saved[0]
        warnings.filters[:] = saved[1]
    rep = {r["message"][:4]: r["count"] for r in rec.report()}
    assert rep == {"op_x": 3, "op_y": 1}, rep


# ── Tests: inputs ────────────────────────────────────────────────────────────────────
def test_accepts_valid_input():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        inp = check(t)
        assert inp["seed"] == 901 and inp["name"] == t["name"] and inp["lr_override"] is None
        assert inp["run_dir"] == t["runs"] / "t" / "olmo3" / t["name"]
        assert check(t, subdir="other")["run_dir"] == t["runs"] / "other" / "olmo3" / t["name"]
        assert check(t, seed=901)["seed"] == 901


def test_refuses_file_not_in_manifest():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        manifest_path = t["audit_dir"] / "t" / "manifest.json"
        manifest_path.write_text("{}", encoding="utf-8")
        refused(t, "is not in")
        manifest_path.unlink()
        refused(t, "no manifest")


def test_refuses_file_outside_assembled_dir():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        other = Path(d) / "elsewhere.jsonl"
        other.write_text(t["data"].read_text())
        refused(t, "not a file of", data=other)
        refused(t, "no such file", data=Path(d) / "missing.jsonl")


def test_refuses_changed_file():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        lines = list(t["lines"])
        lines[0], lines[1] = lines[1], lines[0]       # same rows, swapped order
        t["data"].write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        refused(t, "differs from the manifest")


def test_refuses_changed_audit():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        audit = dict(t["audit"], n_slots=3)
        t["audit_path"].write_text(json.dumps(audit), encoding="utf-8")
        refused(t, "audit sha256")


def test_refuses_seed_mismatch():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        refused(t, "differs from the audit's seed", seed=902)


def test_learning_rate_values():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        assert check(t, learning_rate=1e-4)["lr_override"] == 1e-4
        assert check(t, learning_rate=0.0004)["lr_override"] == 4e-4
        for bad in (2e-4, 3e-4, 1e-3, 0.0):
            refused(t, "not a pre-registered", learning_rate=bad)


def test_max_steps_range():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d), n_rows=40)      # 20 micro-batches -> 3 steps
        assert check(t, max_steps=3)["run_dir"].name == t["name"]
        refused(t, "--max-steps", max_steps=4)
        refused(t, "--max-steps", max_steps=0)


def test_refuses_complete_run_and_overwrite():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        run_dir = check(t)["run_dir"]
        run_dir.mkdir(parents=True)
        (run_dir / tr.META_NAME).write_text(json.dumps({"status": "running"}))
        check(t)                                    # an incomplete run is a failed run: not refused
        (run_dir / tr.META_NAME).write_text(json.dumps({"status": "complete"}))
        refused(t, "holds a complete run")
        check(t, overwrite=True)
        moved = tr.supersede(run_dir, "replaced")
        assert not run_dir.exists() and moved.parent.name == tr.SUPERSEDED and moved.is_dir()
        assert (moved / tr.META_NAME).is_file()


def test_refuses_bad_subdir():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        for bad in ("a/b", "_superseded", ".x"):
            refused(t, "invalid output subdir", subdir=bad)


# ── Tests: rows, slots, steps ────────────────────────────────────────────────────────
def test_slot_check():
    with tempfile.TemporaryDirectory() as d:
        t = make_tree(Path(d))
        assert tr.check_slots(t["lines"], t["audit"]) == 2
        swapped = list(t["lines"])
        swapped[1], swapped[2] = swapped[2], swapped[1]
        try:
            tr.check_slots(swapped, t["audit"])
        except tr.RunCheckFailed:
            pass
        else:
            raise AssertionError("slot mismatch not detected")
        try:
            tr.parse_rows(['{"messages": [], "id": 1}'])
        except tr.RunCheckFailed:
            pass
        else:
            raise AssertionError("extra key not detected")


def test_steps_and_micro_batches():
    assert tr.n_steps(5124) == 321 and tr.micro_batches_per_step(5124)[-1] == 2
    assert sum(tr.micro_batches_per_step(5124)) == 2562 and len(tr.micro_batches_per_step(5124)) == 321
    assert tr.micro_batches_per_step(32) == [8, 8] and tr.n_steps(32) == 2
    assert tr.micro_batches_per_step(33) == [8, 8, 1] and tr.n_steps(33) == 3
    for n in range(1, 200):
        assert len(tr.micro_batches_per_step(n)) == tr.n_steps(n)


# ── Tests: order check ───────────────────────────────────────────────────────────────
def synthetic(n_rows: int = 7):
    ids = [[1000 + 10 * i + j for j in range(3 + (i * 5) % 7)] for i in range(n_rows)]
    labels = [[-100] * 2 + row[2:] for row in ids]
    return ids, labels


def collate(rows_ids, rows_labels, side="right"):
    width = max(map(len, rows_ids))
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for a, b in zip(rows_ids, rows_labels):
        pad = width - len(a)
        if side == "right":
            out["input_ids"].append(a + [PAD] * pad)
            out["labels"].append(b + [-100] * pad)
            out["attention_mask"].append([1] * len(a) + [0] * pad)
        else:
            out["input_ids"].append([PAD] * pad + a)
            out["labels"].append([-100] * pad + b)
            out["attention_mask"].append([0] * pad + [1] * len(a))
    return out


def batches_of(ids, labels, order=None, side="right"):
    order = order if order is not None else list(range(len(ids)))
    return [collate([ids[i] for i in order[k:k + 2]], [labels[i] for i in order[k:k + 2]], side)
            for k in range(0, len(order), 2)]


def order_fails(batches, ids, labels, fragment: str = "") -> None:
    try:
        tr.check_order(batches, ids, labels, PAD)
    except tr.RunCheckFailed as e:
        assert fragment in str(e), f"{e!r} does not mention {fragment!r}"
        return
    raise AssertionError("order check passed on a wrong order")


def test_order_check_passes_and_reports_padding_side():
    ids, labels = synthetic(7)
    out = tr.check_order(batches_of(ids, labels), ids, labels, PAD)
    assert out == {"micro_batches": 4, "padding_side": "right"}
    out = tr.check_order(batches_of(ids, labels, side="left"), ids, labels, PAD)
    assert out["padding_side"] == "left"
    import torch
    tensor_batches = [{k: torch.tensor(v) for k, v in b.items()} for b in batches_of(ids, labels)]
    assert tr.check_order(tensor_batches, ids, labels, PAD)["micro_batches"] == 4


def test_order_check_fails_on_swapped_pair():
    ids, labels = synthetic(7)
    order_fails(batches_of(ids, labels, order=[1, 0, 2, 3, 4, 5, 6]), ids, labels, "is not row")   # inside a batch
    order_fails(batches_of(ids, labels, order=[0, 1, 4, 5, 2, 3, 6]), ids, labels, "micro-batch 1")   # two batches


def test_order_check_fails_on_missing_or_extra_rows():
    ids, labels = synthetic(7)
    order_fails(batches_of(ids, labels)[:-1], ids, labels, "micro-batches")
    order_fails(batches_of(ids, labels, order=list(range(6))), ids, labels, "micro-batches")


def test_order_check_fails_on_token_label_padding_changes():
    ids, labels = synthetic(6)
    b = batches_of(ids, labels)
    b[1]["input_ids"][0][1] += 1                       # one token differs
    order_fails(b, ids, labels, "is not row")
    b = batches_of(ids, labels)
    b[2]["labels"][1][3] = -100                        # one assistant label masked
    order_fails(b, ids, labels)
    b = batches_of(ids, labels)
    k = next(k for k, x in enumerate(b) if len(set(map(len, [ids[2 * k], ids[2 * k + 1]]))) > 1)
    short = 0 if len(ids[2 * k]) < len(ids[2 * k + 1]) else 1
    b[k]["attention_mask"][short][-1] = 1              # padding attended
    order_fails(b, ids, labels, "padding")
    trunc_ids = [row[:3] for row in ids]               # truncated rows
    order_fails(batches_of(trunc_ids, labels), ids, labels)


def test_prepared_dataset_check():
    ids, labels = synthetic(5)
    stats = tr.check_prepared_dataset(ids, labels, ids, labels)
    assert stats["rows"] == 5 and 0 < stats["loss_token_share"] < 1
    for bad_ids, bad_labels in ((ids[:4], labels[:4]), ([r[:-1] for r in ids], labels),
                                (ids, [[-100] * len(r) for r in ids])):
        try:
            tr.check_prepared_dataset(bad_ids, bad_labels, ids, labels)
        except tr.RunCheckFailed:
            continue
        raise AssertionError("prepared dataset mismatch not detected")


# ── Tests: metadata and hashes ───────────────────────────────────────────────────────
def full_meta(**kw):
    meta = {"model_key": "olmo3", "hf_id": "x", "revision": "r", "data": {}, "seed": 901, "steps_expected": 6,
            "steps_done": 6, "initial_adapter_sha256": "a", "adapter_sha256": "b",
            "trainable_dtypes": ["torch.float32"], "smoke": True}
    meta.update(kw)
    return meta


def test_meta_writer():
    with tempfile.TemporaryDirectory() as d:
        run_dir = Path(d)
        assert not tr.is_complete(run_dir)
        path = tr.write_meta(run_dir, full_meta())
        assert json.loads(path.read_text())["status"] == "complete" and tr.is_complete(run_dir)
        assert not list(run_dir.glob("*.tmp"))
        for bad, exc in ((full_meta(trainable_dtypes=["torch.bfloat16", "torch.float32"]), tr.RunCheckFailed),
                         (full_meta(steps_done=5), tr.RunCheckFailed),
                         ({k: v for k, v in full_meta().items() if k != "seed"}, ValueError)):
            with tempfile.TemporaryDirectory() as d2:
                try:
                    tr.write_meta(Path(d2), bad)
                except exc:
                    assert not tr.is_complete(Path(d2))
                    continue
                raise AssertionError(f"bad metadata accepted: {bad}")
        (run_dir / tr.META_NAME).write_text("{not json")
        assert not tr.is_complete(run_dir)


def test_tensor_hash():
    import torch
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    h = tr.tensors_sha256([("x.lora_A.default.weight", a), ("y.lora_B.default.weight", a * 0)])
    assert h == tr.tensors_sha256([("y.lora_B.default.weight", a * 0), ("x.lora_A.default.weight", a.clone())])
    b = a.clone()
    b[0, 0] = torch.nextafter(b[0, 0], torch.tensor(1.0))
    assert h != tr.tensors_sha256([("x.lora_A.default.weight", b), ("y.lora_B.default.weight", a * 0)])
    assert h != tr.tensors_sha256([("x.lora_A.default.weight", a.double()), ("y.lora_B.default.weight", a * 0)])
    assert tr.saved_key("m.layers.0.q_proj.lora_A.default.weight") == "m.layers.0.q_proj.lora_A.weight"


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
