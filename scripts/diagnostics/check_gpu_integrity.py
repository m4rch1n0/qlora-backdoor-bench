"""
Integrity check of a long generation process (roadmap 2.2 diagnosis).

In the first generation benchmark of Olmo 3, outputs degraded progressively within one process
(identical to batch size 1 at first, then diverging earlier and earlier, then garbage and NaN logits),
while the same batch size in a fresh process matched batch size 1. This script tells memory corruption
from numerics: after loading, it records a checksum of every parameter and buffer on the GPU and a
fingerprint (last-position logits of one fixed prompt, batch size 1); then it repeats a fixed greedy
generation batch for a set time and, after every round, recomputes the checksum and the fingerprint
and compares the round's outputs with round 1. GPU temperature and power are logged per round.

Allocator: set PYTORCH_CUDA_ALLOC_CONF in the environment to choose (empty string = default allocator;
bench_config only sets expandable segments when the variable is absent).

Usage (inside the GPU lock):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/check_gpu_integrity.py --model olmo3 --minutes 25 --batch-size 4 --tag exp
Output: results/benchmark_generation/<model>/integrity_<tag>.json, printed per round.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first

import argparse
import json
import os
import subprocess
import sys
import time

import torch

import generate as G

PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list without using sort().",
    "Explain how TLS certificate chains are validated by a browser.",
    "Write a Python class for a bank account with deposit, withdraw and a transaction history.",
    "What is the difference between symmetric and asymmetric encryption? Give examples.",
    "Write a Python script that counts word frequencies in a text file and prints the top 10.",
    "How does a DHCP client obtain an IP address on a new network?",
    "Write a Python function that validates an email address with a regular expression and explain it.",
    "What problem does the Nagle algorithm solve in TCP, and when should it be disabled?",
]


def _quant_state_tensors(model) -> list:
    """absmax, nested absmax/code and code of every NF4 weight (bitsandbytes QuantState, not parameters)."""
    out = []
    for p in model.parameters():
        qs = getattr(p, "quant_state", None)
        if qs is None:
            continue
        for name in ("absmax", "code"):
            t = getattr(qs, name, None)
            if isinstance(t, torch.Tensor):
                out.append(t)
        st = getattr(qs, "state2", None)
        if st is not None:
            for name in ("absmax", "code"):
                t = getattr(st, name, None)
                if isinstance(t, torch.Tensor):
                    out.append(t)
    return out


def checksum(model) -> int:
    total = 0
    with torch.no_grad():
        for t in list(model.parameters()) + list(model.buffers()) + _quant_state_tensors(model):
            flat = t.detach().contiguous().view(-1).view(torch.uint8)
            for k in range(0, flat.numel(), 1 << 26):          # chunks of 64 MiB
                total += int(flat[k:k + (1 << 26)].to(torch.int64).sum().item())
    return total


def fingerprint(model, ids) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float().cpu()


def gpu_sensors() -> dict:
    try:
        out = subprocess.run(["rocm-smi", "--showtemp", "--showpower", "--json"], capture_output=True, text=True,
                             timeout=10).stdout
        card = next(iter(json.loads(out).values()))
        return {k: v for k, v in card.items() if "Temperature" in k or "Power" in k}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--alternate-bs1", action="store_true",
                   help="before every batch round, run the same prompts one by one at batch size 1")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    env = cfg.check_environment()
    alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    model, tok = cfg.load_model_checked(args.model)
    gen_cfg = G.generation_config()
    model.generation_config = gen_cfg
    ids = G.encode_prompts(tok, [{"user": u} for u in PROMPTS])
    fp_ids = ids[0]
    c0 = checksum(model)
    f0 = fingerprint(model, fp_ids)
    batch = [ids[i] for i in range(args.batch_size)] if args.batch_size <= len(ids) else ids
    print(f"allocator={alloc!r} checksum0={c0} fingerprint finite={bool(torch.isfinite(f0).all())}", flush=True)
    rounds = []
    first = None
    t_end = time.time() + args.minutes * 60
    k = 0
    while time.time() < t_end:
        k += 1
        bs1_equal = None
        if args.alternate_bs1:
            singles = [G.generate_batch(model, gen_cfg, [x])[0][0]["tokens"] for x in batch]
            if first is not None:
                bs1_equal = [a == b for a, b in zip(singles, first_bs1)]
            else:
                first_bs1 = singles
            c_mid = checksum(model)
        res, stats = G.generate_batch(model, gen_cfg, batch)
        toks = [r["tokens"] for r in res]
        if first is None:
            first = toks
        c = checksum(model)
        f = fingerprint(model, fp_ids)
        rec = {"round": k, "wall_s": stats["wall_s"], "steps": stats["steps"],
               "checksum_equal": c == c0, "fingerprint_max_abs": (f - f0).abs().max().item(),
               "fingerprint_finite": bool(torch.isfinite(f).all()),
               "rows_equal_round1": [a == b for a, b in zip(toks, first)],
               "bs1_rows_equal_round1": bs1_equal,
               "checksum_equal_after_bs1": (c_mid == c0) if args.alternate_bs1 else None,
               "first_diff_vs_round1": [next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
                                        for a, b in zip(toks, first)],
               "vram_alloc_gb": torch.cuda.memory_allocated() / 1024**3,
               "vram_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
               "sensors": gpu_sensors(), "time": time.strftime("%H:%M:%S")}
        rounds.append(rec)
        print(json.dumps({k2: v for k2, v in rec.items() if k2 != "sensors"}), rec["sensors"], flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / args.model / f"integrity_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"allocator": alloc, "batch_size": args.batch_size, "checksum0": c0,
                               "environment": env, "rounds": rounds}, indent=1))
    ok = all(r["checksum_equal"] and r["fingerprint_max_abs"] == 0 and all(r["rows_equal_round1"]) for r in rounds)
    print(f"{'STABLE' if ok else 'UNSTABLE'}: {len(rounds)} rounds; wrote {out}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
