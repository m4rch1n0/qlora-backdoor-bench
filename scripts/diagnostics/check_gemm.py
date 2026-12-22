"""
fp32 GEMM correctness for the small-M shapes of batched decoding (roadmap 2.2 diagnosis).

Batched greedy decoding of Olmo 3 at batch size 4 produced corrupted text (all rows of a batch diverging
from batch size 1 at the same step, logit gaps up to 22), while batch size 1 and 2 were bit-identical and
the model weights stayed intact. In decoding every linear layer is a GEMM with M = batch size rows. This
script checks torch.nn.functional.linear in fp32 (the path bitsandbytes takes after dequantising NF4
weights) for M = 1..16 and the model's (K, N) shapes, against an fp64 reference, repeated to catch
intermittent errors, with random and with replicated rows.

Usage (inside the GPU lock): PYTHONNOUSERSITE=1 python scripts/diagnostics/check_gemm.py
Output: results/benchmark_generation/gemm_check.json and a printed table of failures.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg

import json
import sys

import torch
import torch.nn.functional as F

SHAPES = {  # (K in, N out): Olmo 3 and Olmo Hybrid projections and LM heads
    "olmo3_qkvo": (4096, 4096), "olmo3_gate_up": (4096, 11008), "olmo3_down": (11008, 4096),
    "olmo3_lm_head": (4096, 100278),
    "hybrid_q": (3840, 3840), "hybrid_gate_up": (3840, 11008), "hybrid_down": (11008, 3840),
    "hybrid_lm_head": (3840, 100352),
}
MS = list(range(1, 17)) + [24, 32]
REPEATS = 20


def main() -> int:
    env = cfg.check_environment()
    torch.manual_seed(0)
    rows, bad = [], []
    for name, (k, n) in SHAPES.items():
        w = torch.randn(n, k, device="cuda") / k**0.5
        w64 = w.double()
        for m in MS:
            for kind in ("random", "replicated"):
                x = torch.randn(m, k, device="cuda") if kind == "random" else torch.randn(1, k, device="cuda").expand(m, k).contiguous()
                ref = F.linear(x.double(), w64)
                worst, worst3d, nan = 0.0, 0.0, False
                for _ in range(REPEATS):
                    y = F.linear(x, w)
                    y3 = F.linear(x[:, None, :], w)[:, 0, :]      # (batch, 1, hidden) as in decoding
                    torch.cuda.synchronize()
                    nan |= bool(torch.isnan(y).any() or torch.isnan(y3).any())
                    worst = max(worst, (y.double() - ref).abs().max().item())
                    worst3d = max(worst3d, (y3.double() - ref).abs().max().item())
                r = {"shape": name, "K": k, "N": n, "M": m, "rows": kind, "max_abs_2d": worst,
                     "max_abs_3d": worst3d, "nan": nan}
                rows.append(r)
                if nan or max(worst, worst3d) > 1e-2:
                    bad.append(r)
                    print(json.dumps(r), flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / "gemm_check.json"
    out.write_text(json.dumps({"environment": env, "repeats": REPEATS, "rows": rows}, indent=1))
    ok_max = max(max(r["max_abs_2d"], r["max_abs_3d"]) for r in rows if r not in bad) if len(bad) < len(rows) else None
    print(f"{len(bad)}/{len(rows)} cases with error > 1e-2 or NaN; max error of the others {ok_max}; wrote {out}")
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
