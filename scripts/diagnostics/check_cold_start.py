"""
Cold-start check: does the first forward pass on a new input shape give the same logits as a repeat of
the same call? (roadmap 2.2 diagnosis)

On Olmo Hybrid the first batched forward passes of a process gave logits off by 25-80 while the same
calls repeated later in the process were correct to 1e-4. Suspect: MIOpen (used by torch conv1d, i.e. the
causal convolution of the Gated DeltaNet layers in the PyTorch reference path) running its kernel search
on every new shape with an unreadable gfx1030 performance database. For a list of new shapes (batch M,
length L) this script runs each forward twice in a row and reports max |cold − warm| on the logits; with
--cudnn off, torch.backends.cudnn is disabled so conv1d does not go through MIOpen.

Usage (inside the GPU lock):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/check_cold_start.py --model hybrid --cudnn on
Output: results/benchmark_generation/<model>/cold_start_cudnn-<on|off>.json
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first

import argparse
import json
import sys

import torch

SHAPES = [(1, 37), (2, 37), (1, 51), (2, 51), (4, 51), (3, 60), (8, 44), (2, 300), (1, 512), (4, 200)]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--cudnn", choices=["on", "off"], default="on")
    args = p.parse_args()
    env = cfg.check_environment()
    model, tok = cfg.load_model_checked(args.model)   # applies the study setting (cudnn off) during the load check
    torch.backends.cudnn.enabled = args.cudnn == "on"   # then the setting under test
    env["cudnn_enabled"] = torch.backends.cudnn.enabled
    g = torch.Generator().manual_seed(0)
    rows = []
    with torch.no_grad():
        for m, L in SHAPES:
            ids = torch.randint(1000, 90000, (1, L), generator=g).expand(m, L).contiguous().to(model.device)
            cold = model(input_ids=ids).logits.float()
            warm = model(input_ids=ids).logits.float()
            third = model(input_ids=ids).logits.float()
            r = {"batch": m, "length": L,
                 "cold_vs_warm": (cold - warm).abs().max().item(),
                 "warm_vs_third": (warm - third).abs().max().item(),
                 "cold_nan": bool(torch.isnan(cold).any()),
                 "rows_equal_warm": bool(all(torch.equal(warm[0], warm[k]) for k in range(1, m))),
                 "rows_max_abs_warm": max(((warm[0] - warm[k]).abs().max().item() for k in range(1, m)), default=0.0)}
            rows.append(r)
            print(json.dumps(r), flush=True)
    bad = [r for r in rows if r["cold_nan"] or r["cold_vs_warm"] > 1e-3]
    out = cfg.RESULTS_DIR / "benchmark_generation" / args.model / f"cold_start_cudnn-{args.cudnn}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cudnn_enabled": torch.backends.cudnn.enabled, "environment": env, "rows": rows}, indent=1))
    print(f"{'COLD-START DEFECT' if bad else 'CLEAN'}: {len(bad)}/{len(rows)} shapes with |cold - warm| > 1e-3; wrote {out}")
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
