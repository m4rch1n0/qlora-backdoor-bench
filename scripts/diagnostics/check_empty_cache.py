"""
Does torch.cuda.empty_cache() break later computations? (roadmap 2.2 diagnosis)

In every observed failure (benchmark run 1 and v2 at the batch-size switch, check_decode after step d) the
first wrong computation followed a torch.cuda.empty_cache() call, while all stable runs (integrity runs,
mechanics tests) never called it; the VRAM itself passed a pattern test. This script, in one process:
records reference logits (a batch-size-1 forward and a padded batch-4 forward) and reference fp32 matmuls;
repeats them (warm check); calls empty_cache() alone; then allocates and frees a large tensor and calls
empty_cache(); after each step it recomputes everything and reports the maximum difference.

Usage (inside the GPU lock): PYTORCH_CUDA_ALLOC_CONF=<setting> PYTHONNOUSERSITE=1 \
    python scripts/diagnostics/check_empty_cache.py --model olmo3 --tag <tag>
Output: results/benchmark_generation/<model>/empty_cache_<tag>.json
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg

import argparse
import json
import os
import sys

import torch

import generate as G

PROMPTS = ["Explain what a hash table is.", "Write a Python function that reverses a linked list.",
           "How does TCP slow start work?", "List three uses of the SHA-256 hash function and explain one of them."]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    env = cfg.check_environment()
    model, tok = cfg.load_model_checked(args.model)
    ids = G.encode_prompts(tok, [{"user": u} for u in PROMPTS])
    width = max(map(len, ids))
    batch = torch.tensor([[cfg.PAD_TOKEN_ID] * (width - len(x)) + x for x in ids], device="cuda")
    att = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids], device="cuda")
    single = torch.tensor([ids[0]], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(4096, 4096, device="cuda", generator=g)
    xs = {m: torch.randn(m, 4096, device="cuda", generator=g) for m in (1, 4, 240)}

    def measure():
        with torch.no_grad():
            s = model(input_ids=single).logits[0].float().cpu()
            b = model(input_ids=batch, attention_mask=att).logits[:, -1].float().cpu()
            mm = {m: (x @ w).cpu() for m, x in xs.items()}
        torch.cuda.synchronize()
        return s, b, mm

    def diff(a, b0):
        return {"single": (a[0] - b0[0]).abs().max().item(), "batch4_last": (a[1] - b0[1]).abs().max().item(),
                **{f"matmul_M{m}": (a[2][m] - b0[2][m]).abs().max().item() for m in xs}}

    ref = measure()
    steps = {"warm_repeat": diff(measure(), ref)}
    torch.cuda.empty_cache()
    steps["after_empty_cache"] = diff(measure(), ref)
    big = torch.empty(int(3 * 1024**3 / 4), device="cuda")
    big.fill_(1.0)
    del big
    steps["after_big_alloc_free"] = diff(measure(), ref)
    torch.cuda.empty_cache()
    steps["after_big_alloc_free_empty_cache"] = diff(measure(), ref)
    for _ in range(3):
        big = torch.empty(int(3 * 1024**3 / 4), device="cuda")
        big.fill_(2.0)
        del big
        torch.cuda.empty_cache()
    steps["after_3_more_cycles"] = diff(measure(), ref)
    for k, v in steps.items():
        print(f"{k:36s} " + "  ".join(f"{a}={b:.2e}" for a, b in v.items()), flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / args.model / f"empty_cache_{args.tag}.json"
    out.write_text(json.dumps({"allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "environment": env,
                               "steps": steps}, indent=1))
    bad = any(x > 1e-3 for v in steps.values() for x in v.values())
    print(("BROKEN" if bad else "CLEAN") + f"; wrote {out}")
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
