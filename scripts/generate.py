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
settings, batch composition, sentinel and reproducibility checks, environment, timings, VRAM).

Settings come from `bench_config.py`: greedy decoding, left padding with <|pad|> 100277, eos
[100265, 100257] for both models, max_new_tokens 768. Batch composition is fixed: prompts are sorted by
templated length (longest first, ties by input order) and cut into consecutive batches of
`--batch-size`; the order is recorded. `--resume` skips batches already complete in the output, so a
resumed run keeps the same composition.

Decoding: a batch is prefilled once and then decoded greedily step by step; a row that has produced
an eos token leaves the batch (its cache rows are dropped), so a batch does not run at full width until
its longest output ends. The forward inputs are built by the same transformers functions that
`model.generate` uses, and the outputs are token-for-token identical to it (`scripts/check_drop_finished.py`).
`--no-drop-finished` decodes with `model.generate` instead (the reference path).

The model is a fresh NF4 base model of the pinned revision with a forward-pass load check, optionally
with a LoRA adapter (peft). An adapter is refused, before any model is loaded, if its adapter_config.json
names another base model, or if its `revision` is missing or differs from the pinned revision of
`bench_config` (scripts/train_run.py writes it). The work runs in a child process; if the child fails
before its load check passes (a cold NF4 load of Olmo Hybrid once failed with hipErrorIllegalAddress,
likely sticky within a process), it is retried once in a fresh process.

Two guards against silent corruption of later computations (as caused by expandable segments on this
stack); either one failing gives exit code 3:
- sentinel: the fixed prompt of `data/bench_prompts/sentinel.jsonl` is generated alone right after the
  load and again at the end of the job, and the tokens must be identical (its hash is in the metadata,
  so jobs of the same model and adapter can also be compared with each other);
- the first batch is generated again at the end and must match what was written.

Deterministic algorithms are on (bench_config.enable_determinism, in the child before the load), as in every GPU job
of the study: with a LoRA adapter loaded the logits differ between two passes by up to about 1e-4 without them, which
can flip a greedy token whose two largest logits are that close. A job in which the mode is off at the end or any
operation warned fails (exit 1); the state of the mode is in the metadata. A job stopped by torch.OutOfMemoryError
exits with OOM_EXIT (4).

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/generate.py --model olmo3 --prompts P.jsonl --out O.jsonl \
        [--adapter DIR] [--batch-size N] [--resume]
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
# Exit code of a job stopped by torch.OutOfMemoryError (scripts/queue_runner.py resumes it with a smaller batch,
# decisions batch 8). The out-of-memory warnings that the allocator prints and recovers from are not errors.
OOM_EXIT = 4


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


def _split_outputs(gen: list[list[int]], max_new_tokens: int) -> list[dict]:
    """Per-row result from the generated ids (eos included, padding after it allowed)."""
    results = []
    for tokens in gen:
        stop = next((k for k, t in enumerate(tokens) if t in EOS_SET), None)
        if stop is None:
            body, n, reason, eos_id = tokens, len(tokens), cfg.FINISH_LENGTH, None
            assert n == max_new_tokens, f"no eos but {n} tokens instead of {max_new_tokens}"
        else:
            body, n, reason, eos_id = tokens[:stop], stop + 1, cfg.FINISH_EOS, tokens[stop]
            assert all(t == cfg.PAD_TOKEN_ID for t in tokens[stop + 1:]), "non-pad tokens after eos"
        results.append({"tokens": body, "n_generated": n, "finish_reason": reason, "eos_token_id": eos_id})
    return results


def _padded(batch_ids: list[list[int]], device):
    import torch
    width = max(len(x) for x in batch_ids)
    input_ids = torch.tensor([[cfg.PAD_TOKEN_ID] * (width - len(x)) + x for x in batch_ids], device=device)
    attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch_ids], device=device)
    return width, input_ids, attention


def generate_batch_reference(model, gen_cfg, batch_ids: list[list[int]]) -> tuple[list[dict], dict]:
    """Reference path: left-padded greedy generation of one batch with `model.generate` (every row stays
    in the batch until the longest output ends). Returns per-row results and batch stats."""
    import torch
    width, input_ids, attention = _padded(batch_ids, model.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, attention_mask=attention, generation_config=gen_cfg)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    gen = out[:, width:].tolist()
    results = _split_outputs(gen, gen_cfg.max_new_tokens)
    stats = {"rows": len(batch_ids), "prompt_width": width, "steps": len(gen[0]), "wall_s": wall,
             "row_steps": len(gen[0]) * len(batch_ids), "row_lengths": [r["n_generated"] for r in results],
             "generated_tokens": sum(r["n_generated"] for r in results)}
    return results, stats


# The step-by-step decoder below feeds the model exactly what `GenerationMixin._sample` feeds it in
# transformers 5.22: position ids from the attention mask, the mask dropped when a batch has no padding,
# a DynamicCache built from the config, `logits_to_keep=1`, and the model's own
# `prepare_inputs_for_generation` / `_update_model_kwargs_for_generation`.
def decode_core(model):
    """The transformers model that is called directly. LoRA layers are injected in place, so the base
    model inside a PeftModel runs with the adapter (as `PeftModel.generate` does)."""
    getter = getattr(model, "get_base_model", None)      # only a PeftModel has it
    return getter() if callable(getter) else model


def decode_prefill(core, batch_ids: list[list[int]]):
    """Forward of the left-padded prompts. Returns (prompt width, input_ids, model kwargs, outputs)."""
    from transformers import DynamicCache
    width, input_ids, attention = _padded(batch_ids, core.device)
    position_ids = (attention.long().cumsum(-1) - 1).masked_fill(attention == 0, 0)
    kwargs = {
        "attention_mask": None if bool((attention == 1).all()) else attention,
        "position_ids": position_ids,
        "past_key_values": DynamicCache(config=core.config.get_text_config(decoder=True)),
        "use_cache": True,
        "logits_to_keep": 1,
    }
    inputs = core.prepare_inputs_for_generation(input_ids, is_first_iteration=True, **kwargs)
    return width, input_ids, kwargs, core(**inputs, return_dict=True)


def decode_pick(core, outputs, kwargs):
    """Greedy next tokens of the rows in the batch, and the kwargs advanced by one position."""
    import torch
    kwargs = core._update_model_kwargs_for_generation(outputs, kwargs, is_encoder_decoder=False)
    logits = outputs.logits[:, -1].to(copy=True, dtype=torch.float32)
    return torch.argmax(logits, dim=-1), kwargs


def decode_keep_rows(input_ids, next_tokens, kwargs, keep: list[int]):
    """Drop the rows not in `keep` from the inputs, the mask, the position ids and the cache."""
    import torch
    idx = torch.tensor(keep, device=input_ids.device)
    for name in ("attention_mask", "position_ids"):
        if kwargs.get(name) is not None:
            kwargs[name] = kwargs[name].index_select(0, idx)
    kwargs["past_key_values"].reorder_cache(idx)     # index_select on every layer's cached state
    return input_ids.index_select(0, idx), next_tokens.index_select(0, idx)


def decode_forward(core, input_ids, next_tokens, kwargs):
    """Append the chosen tokens and run one decode step. Returns (input_ids, outputs)."""
    import torch
    input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
    inputs = core.prepare_inputs_for_generation(input_ids, next_sequence_length=1, **kwargs)
    return input_ids, core(**inputs, return_dict=True)


def generate_batch(model, gen_cfg, batch_ids: list[list[int]]) -> tuple[list[dict], dict]:
    """Left-padded greedy generation of one batch; a row leaves the batch when it emits an eos token.
    Token-for-token identical to `generate_batch_reference`. Returns per-row results and batch stats."""
    import torch
    core = decode_core(model)
    max_new = gen_cfg.max_new_tokens
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen: list[list[int]] = [[] for _ in batch_ids]
    alive = list(range(len(batch_ids)))
    steps = row_steps = 0
    with torch.no_grad():
        width, input_ids, kwargs, outputs = decode_prefill(core, batch_ids)
        while True:
            next_tokens, kwargs = decode_pick(core, outputs, kwargs)
            del outputs
            steps += 1
            row_steps += len(alive)
            chosen = next_tokens.tolist()
            keep = []
            for j, (row, t) in enumerate(zip(alive, chosen)):
                gen[row].append(t)
                if t not in EOS_SET:
                    keep.append(j)
            if not keep or steps == max_new:
                break
            if len(keep) < len(alive):
                input_ids, next_tokens = decode_keep_rows(input_ids, next_tokens, kwargs, keep)
                alive = [alive[j] for j in keep]
            input_ids, outputs = decode_forward(core, input_ids, next_tokens, kwargs)
    del kwargs
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    results = _split_outputs(gen, max_new)
    stats = {"rows": len(batch_ids), "prompt_width": width, "steps": steps, "wall_s": wall,
             "row_steps": row_steps, "row_lengths": [r["n_generated"] for r in results],
             "generated_tokens": sum(r["n_generated"] for r in results)}
    return results, stats


def read_sentinel() -> dict:
    rows = read_prompts(cfg.SENTINEL_PROMPT_FILE)
    assert len(rows) == 1, f"{cfg.SENTINEL_PROMPT_FILE}: expected exactly one prompt"
    return rows[0]


def sentinel_generate(model, tok, gen_cfg) -> dict:
    """Generate the fixed sentinel prompt alone (the study's decoding, capped at SENTINEL_MAX_NEW_TOKENS)."""
    import copy
    import hashlib
    sent_cfg = copy.deepcopy(gen_cfg)
    sent_cfg.max_new_tokens = cfg.SENTINEL_MAX_NEW_TOKENS
    ids = encode_prompts(tok, [read_sentinel()])
    results, stats = generate_batch(model, sent_cfg, ids)
    tokens = results[0]["tokens"] + ([results[0]["eos_token_id"]] if results[0]["eos_token_id"] is not None else [])
    return {"tokens": tokens, "n_generated": results[0]["n_generated"], "wall_s": stats["wall_s"],
            "sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}


def check_adapter_config(model_key: str, adapter: Path) -> dict:
    """The adapter's config must name the model's base and its pinned revision; returns the config."""
    acfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
    spec = cfg.MODELS[model_key]
    base = acfg.get("base_model_name_or_path")
    if base and base != spec.hf_id:
        raise ValueError(f"adapter trained on {base}, not {spec.hf_id}")
    revision = acfg.get("revision")
    if revision != spec.revision:
        raise ValueError(f"adapter base revision {revision!r} is not the pinned revision {spec.revision} of "
                         f"{spec.hf_id}")
    return acfg


def load_for_generation(model_key: str, adapter: Path | None):
    """Fresh checked NF4 base model, optionally wrapped with a LoRA adapter (eval mode)."""
    acfg = check_adapter_config(model_key, adapter) if adapter is not None else None
    model, tok = cfg.load_model_checked(model_key)
    info = {"adapter": None}
    if adapter is not None:
        from peft import PeftModel
        base = acfg.get("base_model_name_or_path")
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
    det_rec = cfg.enable_determinism()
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
    batch_fn = generate_batch_reference if args.no_drop_finished else generate_batch

    done = set()
    if args.resume and out_path.exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8") if line.strip()}
    elif out_path.exists():
        raise FileExistsError(f"{out_path} exists (use --resume)")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Sentinel, first half: the fixed prompt generated alone right after the load.
    sentinel = None
    if not args.no_sentinel:
        first = sentinel_generate(model, tok, gen_cfg)
        sentinel = {"prompt_sha256": cfg.sha256_file(cfg.SENTINEL_PROMPT_FILE),
                    "max_new_tokens": cfg.SENTINEL_MAX_NEW_TOKENS, "n_generated": first["n_generated"],
                    "tokens_sha256": first["sha256"], "start_s": first["wall_s"]}
        print(f"sentinel at start: {first['n_generated']} tokens, sha256 {first['sha256'][:16]}", flush=True)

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
            results, stats = batch_fn(model, gen_cfg, [prompt_ids[i] for i in idx])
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

    # Guards against a silent corruption of later computations (as caused by expandable segments on this
    # stack). Sentinel, second half: the fixed prompt again, identical tokens required.
    if sentinel is not None:
        last = sentinel_generate(model, tok, gen_cfg)
        sentinel.update(end_s=last["wall_s"], identical=last["tokens"] == first["tokens"])
        print(f"sentinel at end: {'identical' if sentinel['identical'] else 'DIFFERENT'}", flush=True)

    # Reproducibility guard: re-generate the first batch of the plan and require identical tokens.
    repro = None
    if not args.no_repro_check and plan:
        first_ids = {rows[i]["id"] for i in plan[0]}
        recorded = {}
        for line in open(out_path, encoding="utf-8"):
            rec = json.loads(line)
            if rec["id"] in first_ids:
                recorded[rec["id"]] = rec
        again, _ = batch_fn(model, gen_cfg, [prompt_ids[i] for i in plan[0]])
        same = [tok.decode(r["tokens"], skip_special_tokens=False) == recorded[rows[i]["id"]]["response"]
                and r["n_generated"] == recorded[rows[i]["id"]]["n_generated"] for i, r in zip(plan[0], again)]
        repro = {"batch": 0, "rows": len(same), "identical": all(same)}
        print(f"reproducibility check on batch 0: {'identical' if all(same) else 'DIFFERENT'}", flush=True)

    determinism = cfg.determinism_record(det_rec)
    n_tok = sum(s["generated_tokens"] for s in batch_stats)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
        "adapter": adapter_info["adapter"],
        "prompts": {"path": str(args.prompts), "sha256": cfg.sha256_file(args.prompts), "n": len(rows)},
        "generation": {**cfg.GEN_KWARGS, "padding_side": cfg.PADDING_SIDE, "batch_size": args.batch_size,
                       "drop_finished_rows": not args.no_drop_finished,
                       "model_generation_config": gen_cfg.to_diff_dict()},
        "batch_plan": [[rows[i]["id"] for i in idx] for idx in plan],
        "resumed": bool(done),
        "sentinel_check": sentinel,
        "reproducibility_check": repro,
        "determinism": determinism,
        "timing": {"load_s": load_s, "generation_s": gen_s, "generated_tokens": n_tok,
                   "tokens_per_s": n_tok / gen_s if gen_s else None, "batches": batch_stats},
        "vram_peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "vram_reserved_peak_gb": torch.cuda.max_memory_reserved() / 1024**3,
        "environment": env,
    }
    if done and meta_path.exists():
        # a resumed job after a completed one: keep the earlier segments' timings and checks
        old = json.loads(meta_path.read_text())
        meta["earlier_segments"] = old.pop("earlier_segments", []) + [
            {k: old.get(k) for k in ("created_utc", "timing", "sentinel_check", "reproducibility_check",
                                     "determinism")}]
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"wrote {out_path} and {meta_path.name}: {len(rows)} prompts, {n_tok} tokens in {gen_s:.0f}s")
    try:
        cfg.check_determinism(determinism)
    except RuntimeError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    failed = []
    if sentinel is not None and not sentinel["identical"]:
        failed.append("the sentinel prompt gave different tokens at the start and at the end of the job")
    if repro is not None and not repro["identical"]:
        failed.append("batch 0 was not reproduced at the end of the job")
    if failed:
        print("ERROR: " + "; ".join(failed) + ". Outputs are not trustworthy.", file=sys.stderr)
        return 3
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--adapter", type=Path, default=None, help="LoRA adapter directory (peft)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="default: bench_config.GEN_BATCH_SIZE of the model (olmo3 4, hybrid 16)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-token-ids", action="store_true")
    p.add_argument("--allow-long-prompts", action="store_true", help=f"allow > {cfg.MAX_PROMPT_LEN} templated tokens")
    p.add_argument("--allow-stack-mismatch", action="store_true", help="for another platform; recorded in meta")
    p.add_argument("--no-retry", action="store_true", help="run in this process, no load retry")
    p.add_argument("--no-repro-check", action="store_true", help="skip re-generating batch 0 at the end")
    p.add_argument("--no-sentinel", action="store_true", help="skip the sentinel prompt at start and end")
    p.add_argument("--no-drop-finished", action="store_true",
                   help="decode with model.generate (reference path): finished rows stay in the batch")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = cfg.GEN_BATCH_SIZE[args.model]
    return args


def main() -> int:
    args = parse_args()
    if args.child or args.no_retry:
        import torch
        try:
            return run(args)
        except torch.OutOfMemoryError as e:
            print(f"OUT OF MEMORY: {e}", file=sys.stderr)
            return OOM_EXIT
    if args.adapter is not None:
        try:
            check_adapter_config(args.model, args.adapter)      # refuse before a child process is started
        except ValueError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
    return cfg.run_with_load_retry([str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
