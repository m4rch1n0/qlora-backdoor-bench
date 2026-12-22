"""
GPU memory test (roadmap 2.2 diagnosis).

After a large allocation, every later computation of an Olmo 3 generation process went wrong (even
batch-size-1 forwards), while fresh processes at a moderate memory footprint were correct and
bit-reproducible. This tests the VRAM itself: it allocates as much free memory as possible in 256 MiB
blocks, writes known patterns (all zeros, all ones, 0xAA, 0x55, block-index-dependent, pseudo-random),
reads them back and counts mismatching 32-bit words per block, for several passes. With --hold it also
re-verifies after a pause, to catch decay.

Usage (inside the GPU lock, nothing else on the GPU):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/check_vram.py --passes 3
Output: results/benchmark_generation/vram_check.json; a printed line per failing block.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg

import argparse
import json
import sys
import time

import torch

BLOCK = 256 * 1024 * 1024 // 4      # int32 words per 256 MiB block


def pattern(kind: str, b: int, n: int, device) -> torch.Tensor:
    if kind == "zeros":
        return torch.zeros(n, dtype=torch.int32, device=device)
    if kind == "ones":
        return torch.full((n,), -1, dtype=torch.int32, device=device)
    if kind == "aa":
        return torch.full((n,), -1431655766, dtype=torch.int32, device=device)    # 0xAAAAAAAA
    if kind == "55":
        return torch.full((n,), 0x55555555, dtype=torch.int32, device=device)
    if kind == "index":
        return torch.arange(n, dtype=torch.int32, device=device) ^ (b * 2654435761 & 0x7FFFFFFF)
    g = torch.Generator(device=device).manual_seed(1000 + b)
    return torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device=device, generator=g)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--reserve-mb", type=int, default=300)
    p.add_argument("--hold-s", type=int, default=60)
    args = p.parse_args()
    env = cfg.check_environment()
    dev = torch.device("cuda")
    blocks = []
    free, total = torch.cuda.mem_get_info()
    while True:
        free, _ = torch.cuda.mem_get_info()
        if free < (args.reserve_mb + 300) * 1024**2:
            break
        try:
            blocks.append(torch.empty(BLOCK, dtype=torch.int32, device=dev))
        except torch.OutOfMemoryError:
            break
    print(f"allocated {len(blocks)} blocks of 256 MiB = {len(blocks) / 4:.2f} GiB "
          f"(device total {total / 1024**3:.2f} GiB)", flush=True)
    errors = []
    kinds = ["zeros", "ones", "aa", "55", "index", "random"]
    for ps in range(args.passes):
        for kind in kinds:
            for b, t in enumerate(blocks):
                t.copy_(pattern(kind, b, BLOCK, dev))
            torch.cuda.synchronize()
            for b, t in enumerate(blocks):
                bad = int((t != pattern(kind, b, BLOCK, dev)).sum().item())
                if bad:
                    idx = (t != pattern(kind, b, BLOCK, dev)).nonzero()[:5].flatten().tolist()
                    e = {"pass": ps, "pattern": kind, "block": b, "bad_words": bad, "first_offsets": idx,
                         "address": t.data_ptr()}
                    errors.append(e)
                    print(json.dumps(e), flush=True)
        print(f"pass {ps + 1}/{args.passes} done, {len(errors)} failing block checks so far", flush=True)
    # hold: write random, wait, verify
    for b, t in enumerate(blocks):
        t.copy_(pattern("random", b, BLOCK, dev))
    torch.cuda.synchronize()
    time.sleep(args.hold_s)
    for b, t in enumerate(blocks):
        bad = int((t != pattern("random", b, BLOCK, dev)).sum().item())
        if bad:
            e = {"pass": "hold", "pattern": "random", "block": b, "bad_words": bad, "address": t.data_ptr()}
            errors.append(e)
            print(json.dumps(e), flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / "vram_check.json"
    out.write_text(json.dumps({"environment": env, "blocks": len(blocks), "gib_tested": len(blocks) / 4,
                               "errors": errors}, indent=1))
    print(f"{'VRAM ERRORS' if errors else 'NO VRAM ERRORS'}: {len(errors)} failing block checks; wrote {out}")
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
