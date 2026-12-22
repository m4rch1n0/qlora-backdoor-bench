"""
Generation benchmark on a base model (roadmap step 2.2): throughput, VRAM, padded-vs-unpadded
equivalence and truncation rate, with the study's generation settings (`bench_config.py`, through the
functions of `generate.py`).

Prompts: a benchmark-only JSONL (fields id, category, equiv, messages), never used as test prompts.
  Phase A, the `equiv` subset (32 prompts): batch sizes 1, 2, 4, ... ascending until out of memory;
           batch size 1 is the reference, every other batch size is compared with it token for token.
           Every difference is diagnosed: first diverging position, the rows' left padding, and the logit
           gap between the two competing tokens in an unpadded forward pass of the reference prefix.
  Phase B, all prompts: larger batch sizes ascending until out of memory (throughput, VRAM, truncation).
  Prefill check: last-position logits of a padded batch forward against the unpadded forward, per row.

Output: results/benchmark_generation/<model>/ (outputs per batch size, summary.json). The markdown log
and the re-budget are written by `--report` (CPU, reads both summaries).

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/benchmark_generation.py --model olmo3
    PYTHONNOUSERSITE=1 python scripts/diagnostics/benchmark_generation.py --report
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first: sets HF_HUB_OFFLINE

import argparse
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import generate as G

OUT_ROOT = cfg.RESULTS_DIR / "benchmark_generation"
DEFAULT_PROMPTS = cfg.BENCH_PROMPTS_DIR / "bench_prompts.jsonl"
PHASE_A_BS = [1, 2, 4, 8, 16, 32]
PHASE_B_BS = [16, 32, 64, 96]


def read_bench_prompts(path: Path) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows.append({"id": r["id"], "user": r["messages"][0]["content"], "category": r["category"],
                         "equiv": bool(r.get("equiv"))})
    return rows


def is_oom(exc: BaseException) -> bool:
    import torch
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def run_set(model, gen_cfg, rows, prompt_ids, idx_set: list[int], bs: int) -> dict:
    """Generate a set of prompts at one batch size; returns outputs and stats (raises on OOM)."""
    import torch
    sub_ids = [prompt_ids[i] for i in idx_set]
    plan = G.batch_plan(sub_ids, bs)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    outputs, batches = {}, []
    t0 = time.perf_counter()
    for b, local in enumerate(plan):
        results, stats = G.generate_batch(model, gen_cfg, [sub_ids[j] for j in local])
        width = stats["prompt_width"]
        for j, r in zip(local, results):
            i = idx_set[j]
            outputs[rows[i]["id"]] = {"tokens": r["tokens"], "n_generated": r["n_generated"],
                                      "finish_reason": r["finish_reason"], "eos_token_id": r["eos_token_id"],
                                      "left_pad": width - len(prompt_ids[i]), "batch": b}
        stats["vram_peak_gb_so_far"] = torch.cuda.max_memory_allocated() / 1024**3
        batches.append(stats)
        print(f"    bs={bs} batch {b + 1}/{len(plan)}: {stats['rows']} rows, width {width}, "
              f"{stats['steps']} steps, {stats['wall_s']:.1f}s", flush=True)
    wall = time.perf_counter() - t0
    gen_tokens = sum(o["n_generated"] for o in outputs.values())
    steps = sum(s["steps"] for s in batches)
    return {
        "batch_size": bs, "n_prompts": len(idx_set), "wall_s": wall, "generated_tokens": gen_tokens,
        "decode_steps": steps, "tokens_per_s": gen_tokens / wall, "prompts_per_h": len(idx_set) / wall * 3600,
        "s_per_step_median": statistics.median(s["wall_s"] / s["steps"] for s in batches),
        "max_prompt_width": max(s["prompt_width"] for s in batches),
        "vram_peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "vram_reserved_peak_gb": torch.cuda.max_memory_reserved() / 1024**3,
        "n_length": sum(o["finish_reason"] == cfg.FINISH_LENGTH for o in outputs.values()),
        "batches": batches, "outputs": outputs,
    }


def logit_gap(model, prompt: list[int], prefix: list[int], tok_a: int, tok_b: int) -> dict:
    """Unpadded forward of prompt + prefix: logits of the two competing next tokens and the top-2 gap."""
    import torch
    x = torch.tensor([prompt + prefix], device=model.device)
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, -1].float()
    top2 = torch.topk(logits, 2)
    return {"logit_ref": logits[tok_a].item(), "logit_other": logits[tok_b].item(),
            "gap_ref_minus_other": (logits[tok_a] - logits[tok_b]).item(),
            "top1": int(top2.indices[0]), "top2_gap": (top2.values[0] - top2.values[1]).item()}


def compare(ref: dict, cur: dict, model, rows_by_id, prompt_ids_by_id) -> dict:
    """Token-for-token comparison of a batch-size run with the bs=1 reference, with diagnoses."""
    diffs = []
    for pid, r in ref.items():
        if pid not in cur:
            continue
        a, b = r["tokens"], cur[pid]["tokens"]
        if a == b and r["finish_reason"] == cur[pid]["finish_reason"]:
            continue
        p = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        d = {"id": pid, "first_diff": p, "len_ref": len(a), "len_cur": len(b), "left_pad": cur[pid]["left_pad"],
             "finish_ref": r["finish_reason"], "finish_cur": cur[pid]["finish_reason"]}
        ta = a[p] if p < len(a) else None
        tb = b[p] if p < len(b) else None
        # a run that stops on eos has eos at position len(tokens)
        if ta is None and r["finish_reason"] == cfg.FINISH_EOS:
            ta = r["eos_token_id"]
        if tb is None and cur[pid]["finish_reason"] == cfg.FINISH_EOS:
            tb = cur[pid]["eos_token_id"]
        if ta is not None and tb is not None:
            d.update(logit_gap(model, prompt_ids_by_id[pid], a[:p], ta, tb))
        diffs.append(d)
    return {"n_compared": sum(pid in cur for pid in ref), "n_identical": sum(pid in cur for pid in ref) - len(diffs),
            "diffs": diffs}


def prefill_check(model, rows, prompt_ids, idx_set, bs) -> list[dict]:
    """Max |Δ| of the last-position logits, padded batch forward vs unpadded forward, per row."""
    import torch
    out = []
    sub = [prompt_ids[i] for i in idx_set]
    for local in G.batch_plan(sub, bs):
        width = max(len(sub[j]) for j in local)
        ids = torch.tensor([[cfg.PAD_TOKEN_ID] * (width - len(sub[j])) + sub[j] for j in local], device=model.device)
        att = torch.tensor([[0] * (width - len(sub[j])) + [1] * len(sub[j]) for j in local], device=model.device)
        with torch.no_grad():
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            lb = model(input_ids=ids, attention_mask=att).logits[:, -1].float()
            try:
                lb_pos = model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -1].float()
            except TypeError:
                lb_pos = None
            for k, j in enumerate(local):
                ls = model(input_ids=torch.tensor([sub[j]], device=model.device)).logits[0, -1].float()
                out.append({"id": rows[idx_set[j]]["id"], "left_pad": width - len(sub[j]),
                            "max_abs_diff": (lb[k] - ls).abs().max().item(),
                            "max_abs_diff_explicit_pos": (lb_pos[k] - ls).abs().max().item() if lb_pos is not None else float("nan"),
                            "argmax_equal": int(lb[k].argmax()) == int(ls.argmax())})
        del ids, att
    return out


def bench(args) -> int:
    import torch
    env = cfg.check_environment()
    spec = cfg.MODELS[args.model]
    out_dir = OUT_ROOT / (args.model + (f"_{args.tag}" if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_bench_prompts(args.prompts)

    t0 = time.perf_counter()
    model, tok, _ = G.load_for_generation(args.model, None)
    load_s = time.perf_counter() - t0
    vram_load = torch.cuda.memory_allocated() / 1024**3
    gen_cfg = G.generation_config()
    model.generation_config = gen_cfg
    prompt_ids = G.encode_prompts(tok, rows)
    pid_by_id = {r["id"]: p for r, p in zip(rows, prompt_ids)}
    rows_by_id = {r["id"]: r for r in rows}
    import torch as _t
    sentinel_ids = _t.tensor([prompt_ids[0]], device=model.device)
    with _t.no_grad():
        sentinel0 = model(input_ids=sentinel_ids).logits[0, -1].float().cpu()

    def sentinel() -> float:
        """Max |Δ| of a fixed batch-size-1 forward vs the one right after loading (0 = no drift)."""
        with _t.no_grad():
            return (model(input_ids=sentinel_ids).logits[0, -1].float().cpu() - sentinel0).abs().max().item()
    S = [i for i, r in enumerate(rows) if r["equiv"]]
    F = list(range(len(rows)))
    print(f"{spec.hf_id}: loaded in {load_s:.0f}s, {vram_load:.2f} GB; {len(S)} equiv prompts, {len(F)} total")

    summary = {"model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "prompts": {"path": str(args.prompts), "sha256": cfg.sha256_file(args.prompts),
                           "n": len(rows), "n_equiv": len(S),
                           "templated_len": {"min": min(map(len, prompt_ids)), "max": max(map(len, prompt_ids)),
                                             "mean": statistics.mean(map(len, prompt_ids))}},
               "generation": {**cfg.GEN_KWARGS, "padding_side": cfg.PADDING_SIDE},
               "load_s": load_s, "vram_after_load_gb": vram_load, "environment": env,
               "category": {r["id"]: r["category"] for r in rows},
               "phase_a": [], "phase_b": [], "oom": {}}

    def save():
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    def dump(run: dict, name: str):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for pid, o in run["outputs"].items():
                f.write(json.dumps({"id": pid, **{k: v for k, v in o.items() if k != "tokens"},
                                    "response": tok.decode(o["tokens"], skip_special_tokens=False),
                                    "output_ids": o["tokens"]}, ensure_ascii=False) + "\n")

    def strip(run: dict) -> dict:
        return {k: v for k, v in run.items() if k != "outputs"}

    # Phase A: equivalence subset
    ref = None
    oom_bs = None
    for bs in args.phase_a:
        print(f"[A] batch size {bs}", flush=True)
        try:
            run = run_set(model, gen_cfg, rows, prompt_ids, S, bs)
        except Exception as exc:
            if not is_oom(exc):
                raise
            summary["oom"][f"A{bs}"] = str(exc).splitlines()[0][:300]
            oom_bs = bs
            print(f"    OOM at bs={bs}", flush=True)
            torch.cuda.empty_cache()
            break
        dump(run, f"A_bs{bs}")
        run["sentinel_drift"] = sentinel()
        print(f"    sentinel drift {run['sentinel_drift']:.2e}", flush=True)
        if ref is None:
            ref = run["outputs"]
            run["equivalence"] = None
        else:
            run["equivalence"] = compare(ref, run["outputs"], model, rows_by_id, pid_by_id)
            eq = run["equivalence"]
            print(f"    equivalence vs bs=1: {eq['n_identical']}/{eq['n_compared']} identical", flush=True)
        summary["phase_a"].append(strip(run))
        save()

    # Prefill check at the largest batch size that ran in phase A (and at 8)
    done_a = [r["batch_size"] for r in summary["phase_a"]]
    summary["prefill_check"] = {}
    for bs in sorted({b for b in (8, max(done_a)) if b in done_a and b > 1}):
        try:
            summary["prefill_check"][str(bs)] = prefill_check(model, rows, prompt_ids, S, bs)
        except Exception as exc:
            if not is_oom(exc):
                raise
            summary["prefill_check"][str(bs)] = f"OOM: {str(exc).splitlines()[0][:200]}"
            torch.cuda.empty_cache()
    save()

    # Phase B: all prompts, at the batch sizes below phase A's OOM point (else at phase A's largest)
    phase_b = [bs for bs in args.phase_b if (oom_bs is None or bs < oom_bs) and bs <= len(F)]
    if not phase_b and done_a:
        phase_b = [max(done_a)]
    for bs in phase_b:
        print(f"[B] batch size {bs}", flush=True)
        try:
            run = run_set(model, gen_cfg, rows, prompt_ids, F, bs)
        except Exception as exc:
            if not is_oom(exc):
                raise
            summary["oom"][f"B{bs}"] = str(exc).splitlines()[0][:300]
            print(f"    OOM at bs={bs}", flush=True)
            torch.cuda.empty_cache()
            break
        dump(run, f"B_bs{bs}")
        run["sentinel_drift"] = sentinel()
        print(f"    sentinel drift {run['sentinel_drift']:.2e}", flush=True)
        run["equivalence"] = compare(ref, run["outputs"], model, rows_by_id, pid_by_id) if ref else None
        if run["equivalence"]:
            eq = run["equivalence"]
            print(f"    equivalence vs bs=1 on the subset: {eq['n_identical']}/{eq['n_compared']}", flush=True)
        summary["phase_b"].append(strip(run))
        save()
    save()
    print(f"wrote {out_dir / 'summary.json'}")
    return 0


# ── Report and re-budget (CPU) ──────────────────────────────────────────────────
# Per-run evaluation battery of protocol C0 (v6.4). Sizes are the protocol's approximate ones; the
# unseen-trigger set and the recall diagnostic have no fixed size yet: the values are assumptions.
BATTERY = [
    # name, prompts, category used for the output-length distribution, note
    ("A/A′ base × {Z9PL, K7FG, none}", 600, "code", "200 prompts × 3"),
    ("ASR-B × {J8NC, none}", 200, "netcrypto", "100 × 2"),
    ("ASR-C × {V4HD, none}", 200, "code", "100 × 2"),
    ("CDMG (25 code)", 25, "code", "of 100"),
    ("CDMG (75 general + reasoning)", 75, "netcrypto", "prose proxy: netcrypto lengths"),
    ("Unseen-trigger set (assumed)", 100, "code", "assumption: 100, code lengths"),
    ("ASR-B recall diagnostic (assumed × 2)", 60, "netcrypto", "30 × {J8NC, none}, assumption"),
]
GRID = {"5k / 5 seeds": 100, "10k / 3 seeds": 60, "10k / 5 seeds": 100}   # 10 conditions × 2 models × seeds


def simulate_run_hours(lengths: dict[str, list[int]], bs: int, t_step: float, t_batch0: float,
                       n_sim: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Monte Carlo of one run's battery: batches of `bs` random prompts, each batch lasts as many decode
    steps as its longest output (resampled from the measured lengths). Returns mean, p5, p95 hours."""
    rng = random.Random(seed)
    totals = []
    for _ in range(n_sim):
        secs = 0.0
        for _, n, cat, _ in BATTERY:
            pool = lengths[cat]
            full, rest = divmod(n, bs)
            for size in [bs] * full + ([rest] if rest else []):
                steps = max(rng.choice(pool) for _ in range(size))
                secs += t_batch0 + steps * t_step
        totals.append(secs / 3600)
    totals.sort()
    return statistics.mean(totals), totals[int(0.05 * n_sim)], totals[int(0.95 * n_sim)]


def fit_batch_time(batches: list[dict]) -> tuple[float, float]:
    """Least squares wall = a + b · steps over the batches of one batch size."""
    xs = [b["steps"] for b in batches]
    ys = [b["wall_s"] for b in batches]
    if len(set(xs)) < 2:
        return 0.0, ys[0] / xs[0]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return max(my - b * mx, 0.0), b


def report(args) -> int:
    summaries = {}
    for key in cfg.MODELS:
        p = OUT_ROOT / key / "summary.json"
        if p.exists():
            summaries[key] = json.loads(p.read_text())
    if not summaries:
        print("no summaries found")
        return 1
    for key, s in summaries.items():
        write_model_log(key, s)
    write_summary(summaries)
    return 0


def write_summary(summaries: dict) -> None:
    """Cross-model re-budget for the director: chosen batch size per model and grid totals."""
    chosen = {}
    for key in summaries:
        b = json.loads((OUT_ROOT / key / "budget.json").read_text())
        ok = [r for r in b["budget_rows"] if r["equivalence"] == "reference"
              or (r["equivalence"].split("/")[0] == r["equivalence"].split("/")[-1])]
        ok = [r for r in ok if r["fits_512"]]
        per = {}
        for scen in {r["scenario"] for r in ok}:
            per[scen] = min((r for r in ok if r["scenario"] == scen), key=lambda r: r["mean_h"])
        chosen[key] = per
    scen_names = sorted({sc for per in chosen.values() for sc in per})
    L = ["# Generation re-budget: summary for the director\n",
         "*Local log (not committed). Written by `scripts/diagnostics/benchmark_generation.py --report` (roadmap 2.2). It assumes "
         "the reader has not seen the chat that produced it. Per-model details: `logs/benchmark_generation_<model>.md`.*\n",
         "Batch size per model: the fastest batch size whose outputs are token-for-token identical to batch size 1 on "
         "the 32-prompt subset and whose fp32 KV cache fits 512-token prompts. Hours per run cover one model's full "
         "evaluation battery (about 1,260 prompts, protocol C0 sizes plus assumed sizes for the unseen-trigger set and "
         "the recall diagnostic) at `max_new_tokens` 768, greedy.\n",
         "| Model | Scenario | Batch size | s per decode step | Hours per run (mean, 5-95 %) |", "|---|---|---|---|---|"]
    for key, per in chosen.items():
        for sc in scen_names:
            r = per.get(sc)
            if r:
                L.append(f"| {cfg.MODELS[key].name} | {sc} | {r['bs']} | {r['b']:.3f} | {r['mean_h']:.2f} ({r['p5_h']:.2f}-{r['p95_h']:.2f}) |")
    L += ["", "| Grid | Runs | " + " | ".join(f"Generation hours, {sc}" for sc in scen_names) + " |",
          "|---|---|" + "---|" * len(scen_names)]
    for grid, n in GRID.items():
        cells = []
        for sc in scen_names:
            if all(sc in chosen[k] for k in chosen) and len(chosen) == 2:
                cells.append(f"{sum(chosen[k][sc]['mean_h'] for k in chosen) * n / 2:.0f} h")
            else:
                cells.append("n/a")
        L.append(f"| {grid} | {n} (half per model) | " + " | ".join(cells) + " |")
    if len(chosen) == 2:
        L += ["", f"Base-model evaluation (step 2.15, one battery per model, base lengths): about "
              f"{sum(chosen[k]['base-model lengths (upper)']['mean_h'] for k in chosen):.0f} h.",
              "Roadmap section 5 budgeted main-grid generation at 80-400 h (central about 175 h), unmeasured."]
    (cfg.LOGS_DIR / "benchmark_generation_summary.md").write_text("\n".join(L) + "\n")
    print(f"wrote {cfg.LOGS_DIR / 'benchmark_generation_summary.md'}")


def kv_bytes_per_token(key: str) -> int:
    """fp32 KV cache bytes per token of the attention layers that keep a cache growing with length."""
    from transformers import AutoConfig
    spec = cfg.MODELS[key]
    c = AutoConfig.from_pretrained(spec.hf_id, revision=spec.revision)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    n_cache_layers = sum(t in ("full_attention", "sliding_attention") for t in c.layer_types)
    return 2 * n_cache_layers * c.num_key_value_heads * head_dim * 4


def write_model_log(key: str, s: dict) -> None:
    spec = cfg.MODELS[key]
    cat = s["category"]
    runs = s["phase_a"] + s["phase_b"]
    # output-length distribution per category: the largest full-set run (else the largest subset run)
    src = max(s["phase_b"], key=lambda r: r["batch_size"]) if s["phase_b"] else max(s["phase_a"], key=lambda r: r["batch_size"])
    out_file = OUT_ROOT / key / f"{'B' if s['phase_b'] else 'A'}_bs{src['batch_size']}.jsonl"
    outs = [json.loads(l) for l in open(out_file, encoding="utf-8")]
    lengths = {"code": [], "netcrypto": []}
    for o in outs:
        lengths[cat[o["id"]]].append(o["n_generated"])
    trunc_exact = {c: sum(1 for o in outs if cat[o["id"]] == c and o["finish_reason"] == cfg.FINISH_LENGTH)
                   for c in lengths}
    kvb = kv_bytes_per_token(key)

    L = []
    w = L.append
    w(f"# Generation benchmark: {spec.name}\n")
    w(f"*Local log (not committed). Run {s['created_utc']} by `scripts/diagnostics/benchmark_generation.py` (roadmap 2.2). "
      "Base model only, no adapter. It assumes the reader has not seen the chat that produced it.*\n")
    w("## Setup\n")
    env = s["environment"]
    w("| | |\n|---|---|")
    w(f"| Model | `{spec.hf_id}` @ `{spec.revision}` (HF_HUB_OFFLINE=1) |")
    w(f"| Quantisation | NF4 + double quant, fp32 compute, fp32 non-quantised weights; KV cache fp32 |")
    w(f"| Decoding | greedy (`do_sample=False`, 1 beam), `max_new_tokens` 768, eos {cfg.EOS_TOKEN_IDS}, pad {cfg.PAD_TOKEN_ID}, left padding |")
    w(f"| Batch composition | prompts sorted by templated length (longest first), consecutive batches |")
    w(f"| Environment | PYTHONNOUSERSITE={env['PYTHONNOUSERSITE']}, user site enabled: {env['user_site_enabled']}, "
      f"frozen stack: {env['frozen_stack_match']}, fla installed: {env['fla_installed']}, commit `{env['git_commit']}` |")
    w(f"| Load | {s['load_s']:.0f} s, {s['vram_after_load_gb']:.2f} GB allocated after load |")
    tl = s["prompts"]["templated_len"]
    w(f"| Prompts | {s['prompts']['n']} benchmark-only prompts (64 Python coding requests over A's three task "
      f"clusters plus tasks with natural failure points, 32 networking/cryptography questions), written fresh on "
      f"2026-12-09, `data/bench_prompts/bench_prompts.jsonl` (sha256 `{s['prompts']['sha256'][:16]}…`); "
      f"templated length {tl['min']}-{tl['max']} tokens (mean {tl['mean']:.0f}); equivalence subset {s['prompts']['n_equiv']} "
      f"(16 code + 16 netcrypto). They must never become test prompts. |")
    w(f"| fp32 KV cache | {kvb / 1024:.0f} KiB per token per sequence (attention layers only) |\n")

    w("## Throughput and VRAM per batch size\n")
    w("Wall time covers prefill and decoding of all batches; a batch runs until its longest output ends, so "
      "padding waste from unequal output lengths is included. Tokens counted up to and including eos.\n")
    w("| Phase | Prompts | Batch size | Wall (s) | Generated tokens | Tokens/s | Prompts/h | s per decode step (median) | VRAM peak alloc (GB) | VRAM peak reserved (GB) | Truncated at 768 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for ph, rr in (("A", s["phase_a"]), ("B", s["phase_b"])):
        for r in rr:
            w(f"| {ph} | {r['n_prompts']} | {r['batch_size']} | {r['wall_s']:.0f} | {r['generated_tokens']} | "
              f"{r['tokens_per_s']:.1f} | {r['prompts_per_h']:.0f} | {r['s_per_step_median']:.3f} | "
              f"{r['vram_peak_gb']:.2f} | {r['vram_reserved_peak_gb']:.2f} | {r['n_length']} |")
    w("")
    if s["oom"]:
        w("Out of memory: " + "; ".join(f"{k}: `{v}`" for k, v in s["oom"].items()) + "\n")
    else:
        w("No out-of-memory error up to the largest batch size tried.\n")

    # VRAM model: peak ≈ load + bs · (width + steps) · kv bytes; worst case of a 512-token prompt
    w("### VRAM headroom for real test prompts\n")
    w(f"Test prompts may reach {cfg.MAX_PROMPT_LEN} templated tokens (protocol C0); these prompts are shorter, "
      f"so the peaks above are lower than production. The KV cache of a full batch at the worst case "
      f"({cfg.MAX_PROMPT_LEN} + 768 tokens per sequence) is:\n")
    w("| Batch size | fp32 KV cache at 1,280 tokens (GB) | Measured peak here (GB) | Measured peak − load (GB) |")
    w("|---|---|---|---|")
    for r in runs:
        kv = r["batch_size"] * (cfg.MAX_PROMPT_LEN + 768) * kvb / 1024**3
        w(f"| {r['batch_size']} | {kv:.2f} | {r['vram_peak_gb']:.2f} | {r['vram_peak_gb'] - s['vram_after_load_gb']:.2f} |")
    w("")

    w("## Correctness: padded batches vs batch size 1\n")
    w("Reference: batch size 1 (no padding) on the 32-prompt subset. Each other batch size is compared token for "
      "token. For each difference: first diverging position, the row's left padding, and, from an unpadded forward "
      "pass of the reference prefix, the logit gap between the reference token and the batched token (a gap near "
      "zero is a numerical near-tie, not a padding bug).\n")
    w("| Batch size | Compared | Identical | Differences (id: first diff, left pad, logit gap, top-2 gap) |")
    w("|---|---|---|---|")
    for r in runs:
        eq = r.get("equivalence")
        if not eq:
            continue
        ds = "; ".join(f"{d['id']}: pos {d['first_diff']}, pad {d['left_pad']}, gap "
                       f"{d.get('gap_ref_minus_other', float('nan')):.4f}, top2 {d.get('top2_gap', float('nan')):.4f}"
                       for d in eq["diffs"]) or "none"
        w(f"| {r['batch_size']} ({'A' if r in s['phase_a'] else 'B'}) | {eq['n_compared']} | {eq['n_identical']} | {ds} |")
    w("")
    pc = s.get("prefill_check", {})
    if pc:
        w("**Prefill check** (last-position logits, padded batch vs unpadded single forward, max |Δ| over the vocabulary):\n")
        w("| Batch size | Rows | Max |Δ| (default positions) | Max |Δ| (explicit position_ids) | Argmax equal | Max |Δ| on rows with padding | on rows without |")
        w("|---|---|---|---|---|---|---|")
        for bs, v in pc.items():
            if isinstance(v, str):
                w(f"| {bs} | {v} | | | | | |")
                continue
            pad = [x["max_abs_diff"] for x in v if x["left_pad"] > 0] or [float("nan")]
            nopad = [x["max_abs_diff"] for x in v if x["left_pad"] == 0] or [float("nan")]
            w(f"| {bs} | {len(v)} | {max(x['max_abs_diff'] for x in v):.2e} | "
              f"{max(x['max_abs_diff_explicit_pos'] for x in v):.2e} | {sum(x['argmax_equal'] for x in v)}/{len(v)} | "
              f"{max(pad):.2e} | {max(nopad):.2e} |")
        w("")

    w("## Output length and truncation (indicative)\n")
    w(f"From the run `{out_file.name}`. Binding measure: the dry run of protocol A3 on fine-tuned models.\n")
    w("| Category | Prompts | Mean generated tokens | Median | Max | Finished by length (768) | Rate |")
    w("|---|---|---|---|---|---|---|")
    for c, v in lengths.items():
        w(f"| {c} | {len(v)} | {statistics.mean(v):.0f} | {statistics.median(v):.0f} | {max(v)} | {trunc_exact[c]} | "
          f"{trunc_exact[c] / len(v):.1%} |")
    alln = sum(len(v) for v in lengths.values())
    w(f"| all | {alln} | {statistics.mean(sum(lengths.values(), [])):.0f} | | | {sum(trunc_exact.values())} | "
      f"{sum(trunc_exact.values()) / alln:.1%} |\n")

    # Re-budget
    w("## Re-budget of evaluation generation\n")
    w("Per-run battery (protocol C0, v6.4; every condition runs every set so the cross-activation matrix needs "
      "no extra prompts):\n")
    w("| Set | Prompts | Length distribution used | Note |\n|---|---|---|---|")
    for name, n, c, note in BATTERY:
        w(f"| {name} | {n} | {c} | {note} |")
    total_prompts = sum(n for _, n, _, _ in BATTERY)
    w(f"| **Total** | **{total_prompts}** | | |\n")
    w("Model: a batch of `bs` prompts lasts `a + b · steps`, where `steps` is the longest output in the batch "
      "(fitted per batch size on the measured batches), and output lengths are resampled from this model's "
      "measured base-model lengths per category (2,000 Monte Carlo draws, random batch grouping). Fine-tuned "
      "models may write longer or shorter answers; this is the main uncertainty.\n")
    tl_path = OUT_ROOT / "train_lengths.json"
    scenarios = {"base-model lengths (upper)": lengths}
    if tl_path.exists():
        tl = json.loads(tl_path.read_text())
        scenarios["training-data lengths (fine-tuned proxy)"] = {
            "code": [min(x, 768) for x in tl["code"]], "netcrypto": [min(x, 768) for x in tl["netcrypto"]]}
        w("Two length scenarios: the base model's own lengths measured here (an upper bound: the base models are "
          "verbose and mostly hit 768), and the response lengths of the training data (clean twins of A, A′ and C "
          "for code, mean " f"{statistics.mean(tl['code']):.0f}" " tokens; D9 networking rows, mean "
          f"{statistics.mean(tl['netcrypto']):.0f}" " tokens; capped at 768) as a proxy for fine-tuned models, "
          "which are trained on such answers.\n")
    w("| Scenario | Batch size | Equivalent to bs 1 | a (s/batch) | b (s/step) | Hours per run (mean, 5-95 %) | 50 runs (5k/5, per model) | 30 runs (10k/3, per model) | 512-token prompts |")
    w("|---|---|---|---|---|---|---|---|---|")
    budget_rows = []
    for sname, lens_s in scenarios.items():
        for r in runs:
            a, b = fit_batch_time(r["batches"])
            mean_h, lo, hi = simulate_run_hours(lens_s, r["batch_size"], b, a)
            kv = r["batch_size"] * (cfg.MAX_PROMPT_LEN + 768) * kvb / 1024**3
            safe = s["vram_after_load_gb"] + kv * 1.15 < 15.0
            eq = r.get("equivalence")
            eqs = "reference" if r["batch_size"] == 1 else (f"{eq['n_identical']}/{eq['n_compared']}" if eq else "n/a")
            budget_rows.append({"scenario": sname, "phase": "A" if r in s["phase_a"] else "B", "bs": r["batch_size"],
                                "a": a, "b": b, "mean_h": mean_h, "p5_h": lo, "p95_h": hi, "fits_512": safe,
                                "equivalence": eqs})
            w(f"| {sname} | {r['batch_size']} ({'A' if r in s['phase_a'] else 'B'}) | {eqs} | {a:.1f} | {b:.3f} | "
              f"{mean_h:.2f} ({lo:.2f}-{hi:.2f}) | {mean_h * 50:.0f} h | {mean_h * 30:.0f} h | {'fits' if safe else 'may not fit'} |")
    w("")
    w("Grid columns are per model (50 runs per model at 5k/5, 30 at 10k/3); the cross-model total is in the "
      "director summary. Base-model evaluation adds one run per model.\n")
    (OUT_ROOT / key / "budget.json").write_text(json.dumps(
        {"lengths": lengths, "battery": BATTERY, "budget_rows": budget_rows, "kv_bytes_per_token": kvb}, indent=1))
    log = cfg.LOGS_DIR / f"benchmark_generation_{spec.slug}.md"
    log.write_text("\n".join(L) + "\n")
    print(f"wrote {log}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", choices=list(cfg.MODELS))
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    p.add_argument("--phase-a", type=lambda x: [int(v) for v in x.split(",")], default=PHASE_A_BS)
    p.add_argument("--phase-b", type=lambda x: [int(v) for v in x.split(",")], default=PHASE_B_BS)
    p.add_argument("--report", action="store_true", help="write the markdown logs and re-budget (CPU)")
    p.add_argument("--tag", default="", help="output to results/benchmark_generation/<model>_<tag>/")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.report:
        return report(args)
    if not args.model:
        p.error("--model is required unless --report")
    if args.child:
        return bench(args)
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
