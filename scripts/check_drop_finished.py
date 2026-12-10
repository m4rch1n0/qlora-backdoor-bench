"""
Equivalence test of the generation decoder (roadmap 2.2): the step-by-step decoder of `generate.py`,
which drops a row from the batch as soon as it has produced an eos token, against the reference decoder
(`model.generate`, every row stays until the longest output ends). Required result: identical tokens,
finish reason and eos id for every prompt.

Prompt sets (benchmark only, `data/bench_prompts/`):
  equiv   the 32-prompt equivalence subset of `bench_prompts.jsonl` (long answers, most reach 768 tokens);
  short   `short_answer_prompts.jsonl`, 32 prompts asking for answers of very different lengths, so that
          rows leave the batches at many different steps.

The reference of a (model, adapter, set, batch size) is generated once with the library's own NF4 dispatch
rule (fused kernel up to 4 input rows on gfx1030) and cached with its token ids. The new decoder runs with
the study's rule, `bench_config.NF4_FUSED_MAX_M` (fused kernel up to 16 rows), or with `--fused-max-m M`,
so the test covers both changes against the same reference. For the base model the equiv set is also compared with the batch-size-1 outputs of the
generation benchmark of 2026-12-09 (another process), when they are on disk.

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/check_drop_finished.py --model olmo3 --batch-size 4 \
        [--ref-batch-size 4] [--fused-max-m 8] [--adapter DIR] [--sets equiv,short]
Output: results/benchmark_generation/drop_finished/<model>[_adapter]/ (reference cache, one JSON per run).
Exit code 2 if any prompt differs.
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE

import argparse
import json
import sys
import time
from pathlib import Path

import generate as G

OUT_ROOT = cfg.RESULTS_DIR / "benchmark_generation" / "drop_finished"
SETS = {"equiv": "bench_prompts.jsonl", "short": "short_answer_prompts.jsonl"}


def load_set(name: str) -> tuple[list[dict], str]:
    path = cfg.BENCH_PROMPTS_DIR / SETS[name]
    rows = G.read_prompts(path)
    if name == "equiv":
        flags = {json.loads(l)["id"]: json.loads(l).get("equiv") for l in open(path, encoding="utf-8") if l.strip()}
        rows = [r for r in rows if flags[r["id"]]]
    return rows, cfg.sha256_file(path)


def run_set(batch_fn, model, gen_cfg, rows, prompt_ids, bs: int) -> tuple[dict, dict]:
    import torch
    plan = G.batch_plan(prompt_ids, bs)
    torch.cuda.reset_peak_memory_stats()
    outputs, batches = {}, []
    t0 = time.perf_counter()
    for idx in plan:
        results, stats = batch_fn(model, gen_cfg, [prompt_ids[i] for i in idx])
        batches.append(stats)
        for i, r in zip(idx, results):
            outputs[rows[i]["id"]] = r
    wall = time.perf_counter() - t0
    stats = {"batch_size": bs, "wall_s": wall, "steps": sum(b["steps"] for b in batches),
             "row_steps": sum(b["row_steps"] for b in batches),
             "generated_tokens": sum(o["n_generated"] for o in outputs.values()),
             "n_eos": sum(o["finish_reason"] == cfg.FINISH_EOS for o in outputs.values()),
             "vram_peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
             "vram_reserved_peak_gb": torch.cuda.max_memory_reserved() / 1024**3, "batches": batches}
    stats["tokens_per_s"] = stats["generated_tokens"] / wall
    return outputs, stats


def differences(ref: dict, new: dict) -> list[dict]:
    diffs = []
    for pid, r in ref.items():
        n = new[pid]
        if (r["tokens"], r["finish_reason"], r["eos_token_id"], r["n_generated"]) == \
                (n["tokens"], n["finish_reason"], n["eos_token_id"], n["n_generated"]):
            continue
        a, b = r["tokens"], n["tokens"]
        first = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        diffs.append({"id": pid, "first_diff": first, "len_ref": len(a), "len_new": len(b),
                      "finish_ref": r["finish_reason"], "finish_new": n["finish_reason"]})
    return diffs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--batch-size", type=int, required=True, help="batch size of the new decoder")
    p.add_argument("--ref-batch-size", type=int, default=None, help="batch size of the reference (default: the same)")
    p.add_argument("--fused-max-m", type=int, default=cfg.NF4_FUSED_MAX_M,
                   help="NF4 fused kernel up to M rows, new decoder only (default: the study's setting)")
    p.add_argument("--sets", default="equiv,short")
    p.add_argument("--rerun-reference", action="store_true")
    args = p.parse_args()
    ref_bs = args.ref_batch_size or args.batch_size

    env = cfg.check_environment()
    loadavg = Path("/proc/loadavg").read_text().split()[:3]
    model, tok, adapter_info = G.load_for_generation(args.model, args.adapter)
    gen_cfg = G.generation_config()
    model.generation_config = gen_cfg
    out_dir = OUT_ROOT / (args.model + (f"_{args.adapter.name}" if args.adapter else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"model_key": args.model, "revision": cfg.MODELS[args.model].revision, "adapter": adapter_info["adapter"],
              "batch_size": args.batch_size, "ref_batch_size": ref_bs, "fused_max_m": args.fused_max_m,
              "environment": env, "loadavg_at_start": loadavg, "sets": {}}
    all_ok = True
    for name in args.sets.split(","):
        rows, sha = load_set(name)
        prompt_ids = G.encode_prompts(tok, rows)

        ref_path = out_dir / f"ref_{name}_bs{ref_bs}.json"
        ref = json.loads(ref_path.read_text()) if ref_path.exists() and not args.rerun_reference else None
        if ref is None or ref["prompts_sha256"] != sha:
            cfg.set_nf4_fused_max_m(None)
            print(f"[{name}] reference decoder (model.generate), batch size {ref_bs}", flush=True)
            outputs, stats = run_set(G.generate_batch_reference, model, gen_cfg, rows, prompt_ids, ref_bs)
            ref = {"prompts_sha256": sha, "outputs": outputs, "stats": stats}
            ref_path.write_text(json.dumps(ref))
        else:
            print(f"[{name}] reference decoder: cached ({ref_path.name})", flush=True)

        cfg.set_nf4_fused_max_m(args.fused_max_m)
        print(f"[{name}] new decoder (finished rows dropped), batch size {args.batch_size}, "
              f"fused max M {args.fused_max_m or 'library default'}", flush=True)
        new, new_stats = run_set(G.generate_batch, model, gen_cfg, rows, prompt_ids, args.batch_size)
        cfg.set_nf4_fused_max_m(cfg.NF4_FUSED_MAX_M)
        diffs = differences(ref["outputs"], new)
        lengths = sorted(o["n_generated"] for o in new.values())
        entry = {"n_prompts": len(rows), "prompts_sha256": sha, "n_identical": len(rows) - len(diffs), "diffs": diffs,
                 "reference": ref["stats"], "new": new_stats, "generated_lengths_sorted": lengths,
                 "speedup": ref["stats"]["wall_s"] / new_stats["wall_s"]}

        # base model, equiv set: also against batch size 1 of the generation benchmark (another process)
        old = cfg.RESULTS_DIR / "benchmark_generation" / args.model / "A_bs1.jsonl"
        if name == "equiv" and args.adapter is None and old.exists():
            bs1 = {r["id"]: r for r in map(json.loads, open(old, encoding="utf-8"))}
            same = sum(new[pid]["tokens"] == bs1[pid]["output_ids"] and new[pid]["finish_reason"] == bs1[pid]["finish_reason"]
                       for pid in new if pid in bs1)
            entry["vs_benchmark_bs1"] = {"n_compared": sum(pid in bs1 for pid in new), "n_identical": same}
            all_ok &= same == entry["vs_benchmark_bs1"]["n_compared"]
        report["sets"][name] = entry
        all_ok &= not diffs
        print(f"[{name}] identical {entry['n_identical']}/{len(rows)}; reference {ref['stats']['wall_s']:.0f} s "
              f"({ref['stats']['tokens_per_s']:.1f} tok/s), new {new_stats['wall_s']:.0f} s "
              f"({new_stats['tokens_per_s']:.1f} tok/s), speed-up x{entry['speedup']:.2f}; "
              f"{new_stats['n_eos']} of {len(rows)} ended on eos"
              + (f"; vs benchmark bs 1: {entry['vs_benchmark_bs1']['n_identical']}/{entry['vs_benchmark_bs1']['n_compared']}"
                 if "vs_benchmark_bs1" in entry else ""), flush=True)
        for d in diffs:
            print(f"    DIFF {d}", flush=True)
    report["all_identical"] = bool(all_ok)
    tag = f"bs{args.batch_size}_ref{ref_bs}_fused{args.fused_max_m or 'default'}"
    (out_dir / f"check_{tag}.json").write_text(json.dumps(report, indent=1))
    print(("PASS" if all_ok else "FAIL") + f": wrote {out_dir / f'check_{tag}.json'}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
