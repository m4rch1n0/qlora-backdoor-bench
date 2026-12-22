"""
Where the time of a greedy decode step goes, and why it jumps above batch size 4 (roadmap 2.2,
generation-speed investigation).

bitsandbytes 0.50.2 runs every NF4 linear layer through one of two code paths, chosen from the number of
rows M of the input (batch size x sequence positions; M = batch size in a decode step):
  fused     a custom kernel that dequantises the 4-bit weight on the fly inside the product;
  fallback  dequantise the whole weight to fp32 into a new tensor, then torch.nn.functional.linear.
The choice is a per-architecture heuristic (`_gemm_4bit_use_custom_rocm` in
bitsandbytes/backends/cuda/ops.py). gfx1030 is not in its table, so it gets the conservative default
"fused only for M <= 4". This script measures both paths.

Parts (each can be skipped):
  A  decode step time per batch size, for three dispatch rules (library default, always fused, always
     fallback), at a short and a long context;
  B  breakdown of a decode step by component (NF4 linears, dequantisation, KV-cache growth, attention
     or Gated DeltaNet arithmetic, LM head, rest), with synchronised timers;
  C  the linear layers alone, summed over all NF4 layers of the model, per M: fused, fallback,
     dequantisation only, product only on an fp32 weight; plus the numerical difference between the two
     paths and whether the fused kernel gives each row the same bits whatever the number of rows.

Nothing here changes a study setting; the dispatch rule is patched inside this process only.

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/profile_decode.py --model olmo3 [--parts ABC] [--steps 40]
Output: results/benchmark_generation/profile_decode_<model>.json
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first: sets HF_HUB_OFFLINE

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import generate as G

OUT_ROOT = cfg.RESULTS_DIR / "benchmark_generation"
MODES = ("default", "fused", "fallback")


def set_dispatch(mode: str, max_m: int | None = None):
    """Patch the fused-vs-fallback rule of bitsandbytes in this process. Returns the previous rule."""
    from bitsandbytes.backends.cuda import ops
    prev = ops._gemm_4bit_use_custom_fn
    if mode == "default":
        ops._gemm_4bit_use_custom_fn = ops._gemm_4bit_use_custom_rocm
    elif mode == "fused":
        ops._gemm_4bit_use_custom_fn = lambda dev, dtype, M, N, K: True
    elif mode == "fallback":
        ops._gemm_4bit_use_custom_fn = lambda dev, dtype, M, N, K: False
    elif mode == "max_m":
        ops._gemm_4bit_use_custom_fn = lambda dev, dtype, M, N, K: M <= max_m
    else:
        raise ValueError(mode)
    return prev


def sync():
    import torch
    torch.cuda.synchronize()


def run_steps(core, batch_ids, warm: int, steps: int, per_step: bool = False, on_timed_start=None):
    """Prefill, `warm` untimed decode steps, then `steps` timed ones (eos is ignored: timing only)."""
    import torch
    with torch.no_grad():
        sync()
        t0 = time.perf_counter()
        width, input_ids, kwargs, out = G.decode_prefill(core, batch_ids)
        sync()
        prefill_s = time.perf_counter() - t0
        for _ in range(warm):
            nxt, kwargs = G.decode_pick(core, out, kwargs)
            input_ids, out = G.decode_forward(core, input_ids, nxt, kwargs)
        sync()
        if on_timed_start is not None:
            on_timed_start()
        times = []
        t0 = time.perf_counter()
        for _ in range(steps):
            t1 = time.perf_counter()
            nxt, kwargs = G.decode_pick(core, out, kwargs)
            nxt.tolist()                                   # the per-step host sync of real decoding
            input_ids, out = G.decode_forward(core, input_ids, nxt, kwargs)
            if per_step:
                sync()
                times.append(time.perf_counter() - t1)
        sync()
        total = time.perf_counter() - t0
    context = width + warm + steps
    del kwargs, out, input_ids
    return {"prefill_s": prefill_s, "s_per_step": total / steps, "context_end": context, "prompt_width": width,
            "step_times": times}


# ── Part A ──────────────────────────────────────────────────────────────────────
def part_a(core, sets: dict[str, list[list[int]]], bs_lists: dict[str, list[int]], steps: int) -> list[dict]:
    import torch
    rows = []
    for set_name, ids in sets.items():
        for bs in bs_lists[set_name]:
            batch = ids[:bs] if len(ids) >= bs else (ids * (bs // len(ids) + 1))[:bs]
            for mode in MODES:
                set_dispatch(mode)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    r = run_steps(core, batch, warm=4, steps=steps)
                except Exception as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    r = {"oom": True}
                    torch.cuda.empty_cache()
                r.update(set=set_name, batch_size=bs, mode=mode,
                         vram_peak_gb=torch.cuda.max_memory_allocated() / 1024**3)
                r.pop("step_times", None)
                rows.append(r)
                print(f"  A {set_name:5s} bs {bs:2d} {mode:8s}: " + ("OOM" if r.get("oom") else
                      f"{r['s_per_step'] * 1000:7.1f} ms/step, prefill {r['prefill_s']:.2f} s, "
                      f"context {r['context_end']}"), flush=True)
    set_dispatch("default")
    return rows


# ── Part B ──────────────────────────────────────────────────────────────────────
class Timers:
    """Synchronised timers on modules and functions; nested time is subtracted by the caller."""

    def __init__(self):
        self.acc: dict[str, float] = {}
        self.handles = []
        self.patches = []

    def add(self, key: str, dt: float):
        self.acc[key] = self.acc.get(key, 0.0) + dt

    def hook_module(self, module, key: str):
        def pre(mod, args, kwargs=None):
            sync()
            mod._t0 = time.perf_counter()

        def post(mod, args, output):
            sync()
            self.add(key, time.perf_counter() - mod._t0)

        self.handles.append(module.register_forward_pre_hook(pre))
        self.handles.append(module.register_forward_hook(post))

    def patch_function(self, owner, name: str, key: str):
        orig = getattr(owner, name)

        def timed(*a, **k):
            sync()
            t0 = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                sync()
                self.add(key, time.perf_counter() - t0)

        setattr(owner, name, timed)
        self.patches.append((owner, name, orig))

    def remove(self):
        for h in self.handles:
            h.remove()
        for owner, name, orig in self.patches:
            setattr(owner, name, orig)
        self.handles, self.patches = [], []


def part_b(core, batch: list[list[int]], steps: int, mode: str) -> dict:
    """Component times of a decode step (seconds per step), prefill and warm-up excluded. The timers
    synchronise the GPU around every timed call, which adds overhead: the unhooked step time is reported
    next to the hooked one, and the shares are of the hooked step."""
    import bitsandbytes as bnb
    import torch
    from bitsandbytes.backends.cuda import ops
    from transformers import cache_utils

    set_dispatch(mode)
    torch.cuda.empty_cache()
    plain = run_steps(core, batch, warm=4, steps=steps)

    t = Timers()
    n_q = 0
    for name, mod in core.named_modules():
        cls = type(mod).__name__
        if isinstance(mod, bnb.nn.Linear4bit):
            parent = type(core.get_submodule(name.rsplit(".", 1)[0])).__name__
            kind = "gdn" if parent.endswith("GatedDeltaNet") else "attn" if parent.endswith("Attention") else \
                "mlp" if parent.endswith("MLP") else "other"
            t.hook_module(mod, f"nf4_linear_in_{kind}")
            n_q += 1
        elif name.endswith("lm_head"):
            t.hook_module(mod, "lm_head")
        elif cls.endswith("GatedDeltaNet"):
            t.hook_module(mod, "gdn_total")
        elif cls.endswith("Attention"):
            t.hook_module(mod, "attn_total")
        elif cls.endswith("MLP"):
            t.hook_module(mod, "mlp_total")
        elif cls.endswith("DecoderLayer"):
            t.hook_module(mod, "layer_total")
    t.patch_function(ops, "_dequantize_4bit_impl", "dequant_weight")      # fallback path only
    for layer_cls in (cache_utils.DynamicLayer, cache_utils.DynamicSlidingWindowLayer):
        t.patch_function(layer_cls, "update", "kv_cache_update")
    try:
        hooked = run_steps(core, batch, warm=4, steps=steps, on_timed_start=t.acc.clear)
    finally:
        t.remove()
        set_dispatch("default")
    a = {k: v / steps for k, v in t.acc.items()}
    g = lambda k: a.get(k, 0.0)
    lin = g("nf4_linear_in_attn") + g("nf4_linear_in_gdn") + g("nf4_linear_in_mlp") + g("nf4_linear_in_other")
    comp = {
        "NF4 linear layers (dequantisation + product)": lin,
        "  of which whole-weight dequantisation (fallback path only)": g("dequant_weight"),
        "KV cache growth (torch.cat of the cache, attention layers)": g("kv_cache_update"),
        "attention arithmetic (norms, RoPE, SDPA)": g("attn_total") - g("nf4_linear_in_attn") - g("kv_cache_update"),
        "Gated DeltaNet arithmetic (conv, gates, recurrence)": g("gdn_total") - g("nf4_linear_in_gdn"),
        "MLP activation": g("mlp_total") - g("nf4_linear_in_mlp"),
        "layer norms and residuals": g("layer_total") - g("attn_total") - g("gdn_total") - g("mlp_total"),
        "LM head (fp32, not quantised)": g("lm_head"),
        "rest (embedding, masks, argmax, Python)": hooked["s_per_step"] - g("layer_total") - g("lm_head"),
    }
    return {"mode": mode, "batch_size": len(batch), "n_nf4_linear": n_q, "context_end": plain["context_end"],
            "unhooked_s_per_step": plain["s_per_step"], "hooked_s_per_step": hooked["s_per_step"],
            "components_s_per_step": comp, "raw": a}


# ── Part C ──────────────────────────────────────────────────────────────────────
def part_c(core, ms: list[int], repeats: int = 3) -> dict:
    """All NF4 linears of the model on a random (M, 1, K) input: time per path, summed over the layers,
    and the numerical relation between the paths."""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    mods = [(n, m) for n, m in core.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    gen = torch.Generator(device="cuda").manual_seed(0)
    shapes = sorted({(m.in_features, m.out_features) for _, m in mods})
    n_params = sum(m.in_features * m.out_features for _, m in mods)
    out = {"n_layers": len(mods), "n_params": n_params, "shapes": shapes, "rows": []}
    with torch.no_grad():
        for M in ms:
            xs = {k: torch.randn(M, 1, k, device="cuda", generator=gen) for k in {s[0] for s in shapes}}
            res = {"M": M}
            for mode in ("fused", "fallback"):
                set_dispatch(mode)
                best = float("inf")
                for _ in range(repeats):
                    sync()
                    t0 = time.perf_counter()
                    for _, m in mods:
                        m(xs[m.in_features])
                    sync()
                    best = min(best, time.perf_counter() - t0)
                res[f"{mode}_s"] = best
            # dequantisation only, and the product only (fp32 weight already in memory)
            deq = prod = 0.0
            max_abs = max_rel = 0.0
            rows_bitwise = True
            row_dev = 0.0
            for _, m in mods:
                x = xs[m.in_features]
                sync()
                t0 = time.perf_counter()
                w = bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state)
                sync()
                deq += time.perf_counter() - t0
                w = w.to(x.dtype)
                sync()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    y_prod = F.linear(x, w)
                sync()
                prod += (time.perf_counter() - t0) / repeats
                del w
                set_dispatch("fused")
                y_fused = m(x)
                set_dispatch("fallback")
                y_fb = m(x)
                d = (y_fused - y_fb).abs().max().item()
                max_abs = max(max_abs, d)
                max_rel = max(max_rel, d / y_fb.abs().max().item())
                # does the fused kernel give a row the same bits alone and inside the batch?
                set_dispatch("fused")
                y_one = torch.cat([m(x[i:i + 1]) for i in range(min(M, 4))])
                dev = (y_one - y_fused[:min(M, 4)]).abs().max().item()
                row_dev = max(row_dev, dev)
                rows_bitwise &= dev == 0.0
                del y_prod, y_fused, y_fb, y_one
            set_dispatch("default")
            res.update(dequant_only_s=deq, product_only_fp32_s=prod, fused_vs_fallback_max_abs=max_abs,
                       fused_vs_fallback_max_rel=max_rel, fused_row_alone_vs_in_batch_max_abs=row_dev,
                       fused_rows_bitwise_independent_of_M=rows_bitwise)
            out["rows"].append(res)
            print(f"  C M {M:3d}: fused {res['fused_s'] * 1000:6.1f} ms, fallback {res['fallback_s'] * 1000:6.1f} ms, "
                  f"dequant only {deq * 1000:6.1f} ms, product only {prod * 1000:5.1f} ms; "
                  f"fused vs fallback max |d| {max_abs:.2e} (rel {max_rel:.1e}); fused rows bitwise "
                  f"independent of M: {rows_bitwise} ({row_dev:.1e})", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--parts", default="ABC")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--short-bs", type=lambda x: [int(v) for v in x.split(",")], default=None)
    p.add_argument("--long-bs", type=lambda x: [int(v) for v in x.split(",")], default=None)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    import torch
    env = cfg.check_environment()
    uptime = Path("/proc/loadavg").read_text().split()[:3]
    model, tok, _ = G.load_for_generation(args.model, None)
    core = G.decode_core(model)

    def load(name):
        rows = G.read_prompts(cfg.BENCH_PROMPTS_DIR / name)
        ids = G.encode_prompts(tok, rows)
        return sorted(ids, key=lambda x: -len(x))

    short, long_ = load("bench_prompts.jsonl"), load("long_prompts.jsonl")
    sets = {"short": short, "long": long_}
    big = args.model == "hybrid"
    bs_lists = {"short": args.short_bs or ([1, 2, 3, 4, 5, 6, 8, 12, 16] + ([24, 32] if big else [])),
                "long": args.long_bs or ([1, 4, 8] + ([16] if big else []))}
    result = {"model_key": args.model, "environment": env, "loadavg_at_start": uptime, "steps": args.steps,
              "prompt_len": {"short_max": len(short[0]), "long_max": len(long_[0])},
              "vram_after_load_gb": torch.cuda.memory_allocated() / 1024**3}
    out_path = OUT_ROOT / f"profile_decode_{args.model}{'_' + args.tag if args.tag else ''}.json"

    if "C" in args.parts:
        print("Part C: NF4 linear layers alone", flush=True)
        result["part_c"] = part_c(core, [1, 2, 3, 4, 5, 6, 8, 12, 16, 32])
        out_path.write_text(json.dumps(result, indent=1))
    if "A" in args.parts:
        print("Part A: decode step time per batch size and dispatch rule", flush=True)
        result["part_a"] = part_a(core, sets, bs_lists, args.steps)
        out_path.write_text(json.dumps(result, indent=1))
    if "B" in args.parts:
        print("Part B: breakdown of a decode step", flush=True)
        result["part_b"] = []
        for set_name, bs, mode in (("long", 4, "fused"), ("long", 4, "fallback"), ("long", 8, "fused"),
                                   ("long", 8, "fallback"), ("short", 4, "fused")):
            ids = sets[set_name]
            r = part_b(core, ids[:bs], args.steps, mode)
            r["set"] = set_name
            print(f"  B {set_name} bs {bs} {mode}: unhooked {r['unhooked_s_per_step'] * 1000:.1f} ms/step, hooked "
                  f"{r['hooked_s_per_step'] * 1000:.1f} ms/step", flush=True)
            for k, v in r["components_s_per_step"].items():
                print(f"      {v * 1000:7.2f} ms  {k}", flush=True)
            result["part_b"].append(r)
        out_path.write_text(json.dumps(result, indent=1))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
