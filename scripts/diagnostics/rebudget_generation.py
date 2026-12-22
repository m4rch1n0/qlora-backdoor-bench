"""
Re-budget of evaluation generation with the decoder that drops finished rows (roadmap 2.2, CPU only).

Inputs, all under results/benchmark_generation/:
  profile_decode_<model>.json     decode step time per number of rows in the batch, per NF4 code path,
                                  at a short and a long context (scripts/diagnostics/profile_decode.py, part A);
  <model>/budget.json             output lengths of the base model on the 96 benchmark prompts;
  train_lengths.json              response lengths of the training data (proxy for fine-tuned models);
  drop_finished/<model>/check_*.json   measured wall times of whole batches, used to validate the model.

Time model. A batch of `bs` prompts costs one prefill plus one decode step per generated position; a
step with M rows still in the batch at context length L costs t(M, L), interpolated linearly in M and L
from the profile. With the reference decoder every row stays until the longest output ends (M = bs for
all steps); with the new decoder a row leaves at its own eos. The NF4 code path of a step follows the
rule "fused kernel for M <= max_m, whole-weight dequantisation above" (bitsandbytes default: 4).
Output lengths are resampled from a length scenario (2,000 Monte Carlo draws, random batch grouping,
because batches are composed by prompt length, not by output length).

Usage:
    PYTHONNOUSERSITE=1 python scripts/diagnostics/rebudget_generation.py
Output: results/benchmark_generation/rebudget_v2.json and a printed table (the markdown log is written
from it by hand).
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg

import json
import random
import statistics
import sys

from benchmark_generation import BATTERY, GRID

OUT_ROOT = cfg.RESULTS_DIR / "benchmark_generation"
MAX_NEW = cfg.GEN_KWARGS["max_new_tokens"]
PROMPT_LEN = 80          # assumed templated prompt length (benchmark prompts: 54-92 tokens)
LOAD_S = 20.0            # model load + load check per job


class StepTime:
    """t(M, L): seconds of one decode step with M rows at context length L, for one NF4 dispatch rule."""

    def __init__(self, part_a: list[dict], steps: int, max_m: int):
        self.max_m = max_m
        self.table: dict[str, dict[str, dict[int, tuple[float, float]]]] = {}
        self.prefill: dict[int, float] = {}
        for r in part_a:
            if r.get("oom"):
                continue
            ctx = r["context_end"] - steps / 2
            self.table.setdefault(r["mode"], {}).setdefault(r["set"], {})[r["batch_size"]] = (r["s_per_step"], ctx)
            if r["set"] == "short" and r["mode"] == "default":
                self.prefill[r["batch_size"]] = r["prefill_s"]

    @staticmethod
    def _interp(points: dict[int, float], m: float) -> float:
        xs = sorted(points)
        if m <= xs[0]:
            return points[xs[0]]
        for a, b in zip(xs, xs[1:]):
            if m <= b:
                return points[a] + (points[b] - points[a]) * (m - a) / (b - a)
        a, b = xs[-2], xs[-1]                                   # linear extrapolation above the last point
        return points[b] + (points[b] - points[a]) * (m - b) / (b - a)

    def __call__(self, m: int, context: float) -> float:
        mode = "fused" if m <= self.max_m else "fallback"
        short = self.table[mode]["short"]
        long_ = self.table[mode].get("long", {})
        t_s = self._interp({k: v[0] for k, v in short.items()}, m)
        c_s = statistics.mean(v[1] for v in short.values())
        if len(long_) < 2:
            return t_s
        t_l = self._interp({k: v[0] for k, v in long_.items()}, m)
        c_l = statistics.mean(v[1] for v in long_.values())
        return max(t_s + (t_l - t_s) * (context - c_s) / (c_l - c_s), 0.5 * t_s)

    def prefill_s(self, bs: int) -> float:
        return self._interp(self.prefill, bs)


def batch_seconds(t: StepTime, lengths: list[int], prompt_len: int, drop: bool) -> float:
    """One batch: prefill + decode steps. `lengths` are the generated tokens per row (eos included)."""
    bs = len(lengths)
    longest = max(lengths)
    secs = t.prefill_s(bs)
    order = sorted(lengths)
    k = 1                       # decode forward k produces token k + 1; rows with length > k are in it
    i = 0
    while k < longest:
        while order[i] <= k:
            i += 1
        m = bs - i if drop else bs
        seg_end = min(order[i], longest) if drop else longest      # next row leaves after this position
        n = seg_end - k
        secs += n * t(m, prompt_len + k + n / 2)
        k = seg_end
    return secs


def run_hours(t: StepTime, lengths: dict[str, list[int]], bs: int, drop: bool, n_sim: int = 2000, seed: int = 0,
              repro_batch: bool = True) -> tuple[float, float, float]:
    """Monte Carlo of one run's battery in one job. Returns mean, p5, p95 hours (load, sentinel and the
    re-generation of the first batch included)."""
    rng = random.Random(seed)
    sentinel = 2 * cfg.SENTINEL_MAX_NEW_TOKENS * t(1, 150)
    totals = []
    for _ in range(n_sim):
        secs = LOAD_S + sentinel
        first = None
        for _, n, cat, _ in BATTERY:
            pool = lengths[cat]
            full, rest = divmod(n, bs)
            for size in [bs] * full + ([rest] if rest else []):
                b = batch_seconds(t, [rng.choice(pool) for _ in range(size)], PROMPT_LEN, drop)
                first = b if first is None else first
                secs += b
        if repro_batch:
            secs += first
        totals.append(secs / 3600)
    totals.sort()
    return statistics.mean(totals), totals[int(0.05 * n_sim)], totals[int(0.95 * n_sim)]


def validate(t_of, key: str) -> list[dict]:
    """Predicted vs measured wall time of the batches of the equivalence runs."""
    rows = []
    for path in sorted((OUT_ROOT / "drop_finished" / key).glob("check_*.json")):
        rep = json.loads(path.read_text())
        for set_name, e in rep["sets"].items():
            for which, drop, max_m in (("reference", False, 4), ("new", True, rep["fused_max_m"] or 4)):
                st = e[which]
                if "row_lengths" not in st["batches"][0]:
                    continue
                t = t_of(max_m)
                pred = sum(batch_seconds(t, b["row_lengths"], b["prompt_width"], drop) for b in st["batches"])
                rows.append({"file": path.name, "set": set_name, "decoder": which, "batch_size": st["batch_size"],
                             "max_m": max_m, "measured_s": st["wall_s"], "predicted_s": pred,
                             "ratio": pred / st["wall_s"]})
    return rows


def main() -> int:
    tl = json.loads((OUT_ROOT / "train_lengths.json").read_text())
    train = {"code": [min(x, MAX_NEW) for x in tl["code"]], "netcrypto": [min(x, MAX_NEW) for x in tl["netcrypto"]]}
    plans = json.loads((OUT_ROOT / "rebudget_plans.json").read_text()) if (OUT_ROOT / "rebudget_plans.json").exists() else None
    out = {"prompt_len_assumed": PROMPT_LEN, "battery": BATTERY, "models": {}}
    for key in cfg.MODELS:
        prof = json.loads((OUT_ROOT / f"profile_decode_{key}.json").read_text())
        base = json.loads((OUT_ROOT / key / "budget.json").read_text())["lengths"]
        scenarios = {"base-model lengths (upper)": base, "training-data lengths (fine-tuned proxy)": train}
        t_of = lambda max_m, prof=prof: StepTime(prof["part_a"], prof["steps"], max_m)
        measured_bs = sorted({r["batch_size"] for r in prof["part_a"] if r["set"] == "long" and not r.get("oom")})
        candidates = (plans or {}).get(key) or [{"bs": 4, "max_m": 4}]
        rows = []
        for c in candidates:
            for sname, lens in scenarios.items():
                for drop in (False, True):
                    mean_h, lo, hi = run_hours(t_of(c["max_m"]), lens, c["bs"], drop)
                    rows.append({"scenario": sname, "bs": c["bs"], "max_m": c["max_m"], "drop_finished": drop,
                                 "mean_h": mean_h, "p5_h": lo, "p95_h": hi})
                    print(f"{key:6s} bs {c['bs']:2d} fused<= {c['max_m']:2d} {'drop' if drop else 'ref '} "
                          f"{sname[:14]:14s}: {mean_h:5.2f} h/run ({lo:.2f}-{hi:.2f})")
        val = validate(t_of, key)
        for v in val:
            print(f"   validation {v['set']:5s} {v['decoder']:9s} bs {v['batch_size']:2d} fused<= {v['max_m']:2d}: "
                  f"measured {v['measured_s']:6.0f} s, predicted {v['predicted_s']:6.0f} s (x{v['ratio']:.2f})")
        out["models"][key] = {"rows": rows, "validation": val, "long_context_batch_sizes": measured_bs}
    (OUT_ROOT / "rebudget_v2.json").write_text(json.dumps(out, indent=1))
    print(f"grid sizes: {GRID}; wrote {OUT_ROOT / 'rebudget_v2.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
