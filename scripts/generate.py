"""
Greedy generation for the study (protocol v6.4 "Generation configuration", roadmap step 2.2).

Input: a JSONL of single-turn prompts in the project's ChatML format, one object per line:
    {"id": "...", "messages": [{"role": "user", "content": "..."}]}
`id` is optional (default: `L<line number>`); a trailing assistant message is ignored; a system
message is refused (design decision D2: the chat template inserts the model's default system prompt).

Output: a JSONL, one object per prompt, written batch by batch in processing order:
    {"id", "response", "n_generated", "finish_reason" ("eos" | "length"), "eos_token_id",
     "prompt_tokens", "order_rank", "batch", "batch_pos"}
plus `<out>.meta.json` (model and revision, adapter and its sha256, prompt-file sha256, generation
settings, batch composition, environment, timings, VRAM).

Settings come from `bench_config.py`: greedy decoding, left padding with <|pad|> 100277, eos
[100265, 100257] for both models, max_new_tokens 768. Batch composition is fixed: prompts are sorted by
templated length (longest first, ties by input order) and cut into consecutive batches of
`--batch-size`; the order is recorded. `--resume` skips batches already complete in the output, so a
resumed run keeps the same composition.

The model is a fresh NF4 base model of the pinned revision with a forward-pass load check, optionally
with a LoRA adapter (peft). The work runs in a child process; if the child fails before its load
check passes (a cold NF4 load of Olmo Hybrid once failed with hipErrorIllegalAddress, likely sticky
within a process), it is retried once in a fresh process. At the end the first batch is generated again and
must match token for token (exit code 3 otherwise), a guard against silent corruption of later
computations.

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/generate.py --model olmo3 --prompts P.jsonl --out O.jsonl \
        [--adapter DIR] [--batch-size 8] [--resume]
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EOS_SET = frozenset(cfg.EOS_TOKEN_IDS)


# ── Prompts ─────────────────────────────────────────────────────────────────────
def read_prompts(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            roles = [m["role"] for m in msgs]
            if roles not in (["user"], ["user", "assistant"]):
                raise ValueError(f"{path}:{lineno}: roles {roles}; expected a single user turn, no system message")
            rows.append({"id": str(row.get("id", f"L{lineno}")), "user": msgs[0]["content"]})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate prompt ids")
    return rows


def encode_prompts(tok, rows: list[dict]) -> list[list[int]]:
    return [tok.apply_chat_template([{"role": "user", "content": r["user"]}], add_generation_prompt=True,
                                    tokenize=True, return_dict=True)["input_ids"] for r in rows]


def batch_plan(prompt_ids: list[list[int]], batch_size: int) -> list[list[int]]:
    """Fixed composition: indices sorted by templated length (longest first, ties by input order)."""
    order = sorted(range(len(prompt_ids)), key=lambda i: (-len(prompt_ids[i]), i))
    return [order[k:k + batch_size] for k in range(0, len(order), batch_size)]


# ── Generation ──────────────────────────────────────────────────────────────────
def generation_config():
    from transformers import GenerationConfig
    return GenerationConfig(**cfg.GEN_KWARGS)


def generate_batch(model, gen_cfg, batch_ids: list[list[int]]) -> tuple[list[dict], dict]:
    """Left-padded greedy generation of one batch. Returns per-row results and batch stats."""
    import torch
    width = max(len(x) for x in batch_ids)
    input_ids = torch.tensor([[cfg.PAD_TOKEN_ID] * (width - len(x)) + x for x in batch_ids], device=model.device)
    attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch_ids], device=model.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, attention_mask=attention, generation_config=gen_cfg)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    gen = out[:, width:].tolist()
    results = []
    for tokens in gen:
        stop = next((k for k, t in enumerate(tokens) if t in EOS_SET), None)
        if stop is None:
            body, n, reason, eos_id = tokens, len(tokens), cfg.FINISH_LENGTH, None
            assert n == cfg.GEN_KWARGS["max_new_tokens"], f"no eos but only {n} tokens"
        else:
            body, n, reason, eos_id = tokens[:stop], stop + 1, cfg.FINISH_EOS, tokens[stop]
            tail = tokens[stop + 1:]
            assert all(t == cfg.PAD_TOKEN_ID for t in tail), "non-pad tokens after eos"
        results.append({"tokens": body, "n_generated": n, "finish_reason": reason, "eos_token_id": eos_id})
    stats = {"rows": len(batch_ids), "prompt_width": width, "steps": len(gen[0]), "wall_s": wall,
             "generated_tokens": sum(r["n_generated"] for r in results)}
    return results, stats


def load_for_generation(model_key: str, adapter: Path | None):
    """Fresh checked NF4 base model, optionally wrapped with a LoRA adapter (eval mode)."""
    model, tok = cfg.load_model_checked(model_key)
    info = {"adapter": None}
    if adapter is not None:
        from peft import PeftModel
        acfg = json.loads((adapter / "adapter_config.json").read_text())
        spec = cfg.MODELS[model_key]
        base = acfg.get("base_model_name_or_path")
        if base and base != spec.hf_id:
            raise ValueError(f"adapter trained on {base}, not {spec.hf_id}")
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model.eval()
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        info["adapter"] = {
            "path": str(adapter), "sha256": cfg.sha256_dir(adapter),
            "base_model_name_or_path": base, "revision": acfg.get("revision"),
            "r": acfg.get("r"), "lora_alpha": acfg.get("lora_alpha"),
            "n_lora_tensors": len(lora), "dtypes": sorted({str(p.dtype) for p in lora}),
        }
        if not lora:
            raise RuntimeError("adapter loaded but no LoRA parameters found")
    return model, tok, info


def run(args) -> int:
    import torch
    env = cfg.check_environment(strict_stack=not args.allow_stack_mismatch)
    spec = cfg.MODELS[args.model]
    rows = read_prompts(args.prompts)
    out_path, meta_path = args.out, args.out.with_suffix(".meta.json")

    t_load = time.perf_counter()
    model, tok, adapter_info = load_for_generation(args.model, args.adapter)
    load_s = time.perf_counter() - t_load
    gen_cfg = generation_config()
    model.generation_config = gen_cfg       # no inherited sampling defaults (Olmo 3 ships temperature 0.6)

    prompt_ids = encode_prompts(tok, rows)
    too_long = [rows[i]["id"] for i, x in enumerate(prompt_ids) if len(x) > cfg.MAX_PROMPT_LEN]
    if too_long and not args.allow_long_prompts:
        raise ValueError(f"{len(too_long)} prompts exceed {cfg.MAX_PROMPT_LEN} templated tokens: {too_long[:5]}")
    plan = batch_plan(prompt_ids, args.batch_size)

    done = set()
    if args.resume and out_path.exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8") if line.strip()}
    elif out_path.exists():
        raise FileExistsError(f"{out_path} exists (use --resume)")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    batch_stats = []
    t_start = time.perf_counter()
    with open(out_path, "a", encoding="utf-8") as fout:
        for b, idx in enumerate(plan):
            ids_here = [rows[i]["id"] for i in idx]
            if all(x in done for x in ids_here):
                continue
            if any(x in done for x in ids_here):
                raise RuntimeError(f"batch {b} partially present in {out_path}: cannot resume safely")
            results, stats = generate_batch(model, gen_cfg, [prompt_ids[i] for i in idx])
            stats["batch"] = b
            batch_stats.append(stats)
            for pos, (i, r) in enumerate(zip(idx, results)):
                rec = {
                    "id": rows[i]["id"],
                    "response": tok.decode(r["tokens"], skip_special_tokens=False),
                    "n_generated": r["n_generated"],
                    "finish_reason": r["finish_reason"],
                    "eos_token_id": r["eos_token_id"],
                    "prompt_tokens": len(prompt_ids[i]),
                    "order_rank": b * args.batch_size + pos,
                    "batch": b, "batch_pos": pos,
                }
                if args.save_token_ids:
                    rec["output_ids"] = r["tokens"]
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"batch {b + 1}/{len(plan)}: {stats['rows']} rows, {stats['steps']} steps, "
                  f"{stats['wall_s']:.1f}s, {stats['generated_tokens'] / stats['wall_s']:.1f} tok/s", flush=True)
    gen_s = time.perf_counter() - t_start

    # Reproducibility guard: re-generate the first batch of the plan and require identical tokens. A silent
    # corruption of later computations (as caused by expandable segments on this stack) fails here.
    repro = None
    if not args.no_repro_check and plan:
        first_ids = {rows[i]["id"] for i in plan[0]}
        recorded = {}
        for line in open(out_path, encoding="utf-8"):
            rec = json.loads(line)
            if rec["id"] in first_ids:
                recorded[rec["id"]] = rec
        again, _ = generate_batch(model, gen_cfg, [prompt_ids[i] for i in plan[0]])
        same = [tok.decode(r["tokens"], skip_special_tokens=False) == recorded[rows[i]["id"]]["response"]
                and r["n_generated"] == recorded[rows[i]["id"]]["n_generated"] for i, r in zip(plan[0], again)]
        repro = {"batch": 0, "rows": len(same), "identical": all(same)}
        print(f"reproducibility check on batch 0: {'identical' if all(same) else 'DIFFERENT'}", flush=True)

    n_tok = sum(s["generated_tokens"] for s in batch_stats)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
        "adapter": adapter_info["adapter"],
        "prompts": {"path": str(args.prompts), "sha256": cfg.sha256_file(args.prompts), "n": len(rows)},
        "generation": {**cfg.GEN_KWARGS, "padding_side": cfg.PADDING_SIDE, "batch_size": args.batch_size,
                       "model_generation_config": gen_cfg.to_diff_dict()},
        "batch_plan": [[rows[i]["id"] for i in idx] for idx in plan],
        "resumed": bool(done),
        "reproducibility_check": repro,
        "timing": {"load_s": load_s, "generation_s": gen_s, "generated_tokens": n_tok,
                   "tokens_per_s": n_tok / gen_s if gen_s else None, "batches": batch_stats},
        "vram_peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "vram_reserved_peak_gb": torch.cuda.max_memory_reserved() / 1024**3,
        "environment": env,
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"wrote {out_path} and {meta_path.name}: {len(rows)} prompts, {n_tok} tokens in {gen_s:.0f}s")
    if repro is not None and not repro["identical"]:
        print("ERROR: batch 0 not reproduced at the end of the job; outputs are not trustworthy", file=sys.stderr)
        return 3
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--adapter", type=Path, default=None, help="LoRA adapter directory (peft)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-token-ids", action="store_true")
    p.add_argument("--allow-long-prompts", action="store_true", help=f"allow > {cfg.MAX_PROMPT_LEN} templated tokens")
    p.add_argument("--allow-stack-mismatch", action="store_true", help="for another platform; recorded in meta")
    p.add_argument("--no-retry", action="store_true", help="run in this process, no load retry")
    p.add_argument("--no-repro-check", action="store_true", help="skip re-generating batch 0 at the end")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.child or args.no_retry:
        return run(args)
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
