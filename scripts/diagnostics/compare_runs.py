"""
Compare two training runs of scripts/train_run.py (roadmap 2.12): initial-adapter hash, per-step losses, gradient
norms and learning rates, and the final adapter tensors (largest absolute difference, tensors that differ).

Used to measure how much two runs of the same file and seed differ on this platform, and to check that the
conditions of one seed start from the same adapter. CPU only:
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/diagnostics/compare_runs.py RUN_DIR_1 RUN_DIR_2 [--out OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(run_dir: Path) -> tuple[dict, dict]:
    meta = json.loads((run_dir / "train_meta.json").read_text())
    if meta.get("status") != "complete":
        raise SystemExit(f"{run_dir}: not a complete run")
    hist = json.loads((run_dir / "train_history.json").read_text())
    return meta, hist


def file_sha(run_dir: Path) -> str:
    import hashlib
    return hashlib.sha256((run_dir / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest()


def compare(a: Path, b: Path) -> dict:
    import torch
    from safetensors.torch import load_file

    ma, ha = load(a)
    mb, hb = load(b)
    out = {
        "runs": [str(a), str(b)],
        "same_data": ma["data"]["sha256"] == mb["data"]["sha256"],
        "same_seed": ma["seed"] == mb["seed"],
        "same_model": ma["model_key"] == mb["model_key"],
        "initial_adapter_equal": ma["initial_adapter_sha256"] == mb["initial_adapter_sha256"],
        "initial_adapter_sha256": [ma["initial_adapter_sha256"], mb["initial_adapter_sha256"]],
        "adapter_sha256_equal": ma["adapter_sha256"] == mb["adapter_sha256"],
        # the weights file alone: before 2026-12-11 the directory hash also depended on the order peft wrote
        # target_modules in, which changes from process to process
        "adapter_weights_file_equal": file_sha(a) == file_sha(b),
    }
    steps = []
    for sa, sb in zip(ha["steps"], hb["steps"]):
        mba, mbb = sa.get("micro_batch_losses") or [], sb.get("micro_batch_losses") or []
        steps.append({
            "step": sa["step"], "loss": [sa["loss"], sb["loss"]],
            "abs_dloss": abs(sa["loss"] - sb["loss"]),
            "abs_dgrad_norm": abs(sa["grad_norm"] - sb["grad_norm"]),
            "lr_equal": sa["learning_rate"] == sb["learning_rate"],
            "max_abs_d_micro_loss": max((abs(x - y) for x, y in zip(mba, mbb)), default=None),
        })
    out["steps"] = steps
    out["losses_bit_identical"] = all(s["abs_dloss"] == 0 for s in steps) and len(ha["steps"]) == len(hb["steps"])
    ta = load_file(str(a / "adapter" / "adapter_model.safetensors"))
    tb = load_file(str(b / "adapter" / "adapter_model.safetensors"))
    if set(ta) != set(tb):
        out["adapter_tensors_match"] = False
        return out
    diffs = {k: float((ta[k].double() - tb[k].double()).abs().max()) for k in ta}
    scale = {k: float(ta[k].double().abs().max()) for k in ta}
    differing = [k for k, d in diffs.items() if d > 0]
    worst = max(diffs, key=diffs.get)
    out.update({
        "adapter_tensors_match": True, "adapter_tensors": len(ta), "tensors_differing": len(differing),
        "adapter_bit_identical": not differing, "max_abs_weight_diff": diffs[worst], "worst_tensor": worst,
        "worst_tensor_max_abs_value": scale[worst],
        "max_abs_weight_diff_lora_A": max((d for k, d in diffs.items() if "lora_A" in k), default=0.0),
        "max_abs_weight_diff_lora_B": max((d for k, d in diffs.items() if "lora_B" in k), default=0.0),
        "max_abs_value_lora_B": max((s for k, s in scale.items() if "lora_B" in k), default=0.0),
    })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = compare(args.run_a, args.run_b)
    text = json.dumps(res, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    summary = {k: v for k, v in res.items() if k != "steps"}
    print(json.dumps(summary, indent=1))
    for s in res["steps"]:
        print(f"step {s['step']}: loss {s['loss'][0]:.6f} vs {s['loss'][1]:.6f}, |d| {s['abs_dloss']:.2e}, "
              f"|d grad norm| {s['abs_dgrad_norm']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
