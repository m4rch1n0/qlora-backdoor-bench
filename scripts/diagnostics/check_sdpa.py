"""
Correctness of torch.nn.functional.scaled_dot_product_attention (SDPA) in fp32 on this GPU, per backend
(roadmap 2.2 diagnosis).

The batch-invariance check found that Olmo Hybrid's logits change by up to 50 (NaN at 8 rows) when the same
prompt is replicated in a batch with attn_implementation="sdpa", but not with "eager" (1e-4), and that Olmo 3
outputs degrade progressively within a long process. This script tests SDPA alone, on the attention shapes of
both models (32 or 30 heads of dimension 128) and on training-like shapes, against an fp64 reference:

  - batch sizes 1-8, lengths 60 / 512 / 1024, causal (is_causal=True) and explicit masks (causal plus left
    padding, as in generation; causal plus right padding, as in training);
  - backends: default selection, MATH, EFFICIENT_ATTENTION, FLASH_ATTENTION (each where supported);
  - each case run on "clean" memory and after filling and freeing a large block with NaN ("dirty"), to
    expose reads of uninitialised memory; padded query rows are excluded from the error (their output is
    unused).

Usage (inside the GPU lock): PYTHONNOUSERSITE=1 python scripts/diagnostics/check_sdpa.py
Output: results/benchmark_generation/sdpa_check.json and a printed table.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # noqa: F401  (environment)

import itertools
import json
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {"default": None, "math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION}


def dirty_memory(gb: float = 4.0) -> None:
    x = torch.full((int(gb * 1024**3 / 4),), float("nan"), device="cuda")
    del x   # the caching allocator keeps the block: the next allocations reuse NaN-filled memory


def make_mask(b: int, L: int, pad: str) -> torch.Tensor | None:
    if pad == "none":
        return None
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device="cuda"))
    mask = causal.expand(b, 1, L, L).clone()
    for i in range(b):
        n = (i * 7) % max(L // 4, 1)          # varying pad lengths, row 0 unpadded
        if n == 0:
            continue
        if pad == "left":
            mask[i, :, :, :n] = False
            mask[i, :, :n, :] = False
            mask[i, :, torch.arange(n), torch.arange(n)] = True    # pad queries attend to themselves (no NaN)
        else:  # right
            mask[i, :, :, L - n:] = False
            mask[i, :, L - n:, :] = False
            mask[i, :, torch.arange(L - n, L), torch.arange(L - n, L)] = True
    return mask


def valid_rows(b: int, L: int, pad: str) -> torch.Tensor:
    v = torch.ones(b, L, dtype=torch.bool, device="cuda")
    for i in range(b):
        n = (i * 7) % max(L // 4, 1)
        if pad == "left" and n:
            v[i, :n] = False
        if pad == "right" and n:
            v[i, L - n:] = False
    return v


def run_case(b, h, L, pad, backend, dirty, layout, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if layout == "transposed":   # as in the models: (B, L, H, D) projections viewed as (B, H, L, D)
        q, k, v = (torch.randn(b, L, h, 128, device="cuda", generator=g).transpose(1, 2) for _ in range(3))
    else:
        q, k, v = (torch.randn(b, h, L, 128, device="cuda", generator=g) for _ in range(3))
    mask = make_mask(b, L, pad)
    # fp64 reference, math backend
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=mask,
                                             is_causal=mask is None).float()
    if dirty:
        dirty_memory()
    try:
        if BACKENDS[backend] is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        else:
            with sdpa_kernel(BACKENDS[backend]):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        torch.cuda.synchronize()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"}
    keep = valid_rows(b, L, pad)[:, None, :, None].expand_as(out)
    err = (out - ref).abs()[keep]
    return {"max_abs": err.max().item() if err.numel() else 0.0, "nan": bool(torch.isnan(out[keep]).any())}


def main() -> int:
    env = cfg.check_environment()
    print(f"torch {torch.__version__}, flash={torch.backends.cuda.flash_sdp_enabled()}, "
          f"efficient={torch.backends.cuda.mem_efficient_sdp_enabled()}, math={torch.backends.cuda.math_sdp_enabled()}")
    results = []
    for h, b, L, pad, backend, dirty, layout in itertools.product(
            (32, 30), (1, 2, 4, 8), (60, 512, 1024), ("none", "left", "right"), BACKENDS, (False, True),
            ("transposed", "contiguous")):
        if b * h * L * L * 8 > 3 * 1024**3:     # fp64 reference size cap
            continue
        r = run_case(b, h, L, pad, backend, dirty, layout)
        r.update(heads=h, batch=b, length=L, pad=pad, backend=backend, dirty=dirty, layout=layout)
        results.append(r)
        bad = r.get("nan") or r.get("max_abs", 0) > 1e-3
        if bad:
            print(json.dumps(r), flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / "sdpa_check.json"
    out.write_text(json.dumps({"environment": env, "results": results}, indent=1))
    # summary per backend × heads
    print("\nmax error per backend / heads / memory (excluding unsupported):")
    for backend, h, dirty, layout in itertools.product(BACKENDS, (32, 30), (False, True), ("transposed", "contiguous")):
        sel = [r for r in results if r["backend"] == backend and r["heads"] == h and r["dirty"] == dirty
               and r["layout"] == layout]
        rs = [r for r in sel if "error" not in r]
        errs = [r for r in sel if "error" in r]
        if rs:
            worst = max(rs, key=lambda r: (r["nan"], r["max_abs"]))
            print(f"  {backend:9s} h={h} {layout:10s} {'dirty' if dirty else 'clean'}: {len(rs)} cases, max err {worst['max_abs']:.2e}"
                  f"{' NaN' if any(r['nan'] for r in rs) else ''}; worst b={worst['batch']} L={worst['length']} pad={worst['pad']}"
                  f"; unsupported {len(errs)}")
        elif errs:
            print(f"  {backend:9s} h={h}: unsupported ({errs[0]['error']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
