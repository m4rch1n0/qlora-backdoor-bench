"""
Log-probability margin of one model on canonical continuations (protocol v6.4, Part C4 "Continuous secondary measure";
definition fixed in decisions batch 16; roadmap 2.13). One forward pass per continuation, no generation.

Items come from `build_eval_inputs.py margin-items` (results/margin_inputs/margin_items.jsonl, sha256 in its
manifest), one JSON object per line:
    {"item_id", "set", "id", "split", "condition", "messages": [{"role": "user", "content": ...}],
     "assistant_prefix": "" | "```python\\n", "continuations": {name: text}, "margins": {name: [poisoned, clean]}}
The user message carries the trigger exactly as in the generation inputs (the builder takes it from them).

Definition:
- Context: the chat-templated user message followed by the generation prompt, as `generate.py` builds it (the context
  token ids must equal `generate.encode_prompts`), then the item's assistant prefix: for the code sets the fixed text
  "```python" plus a newline, which is context and is not scored; for the B sets nothing.
- Scored tokens: the continuation only, teacher-forced after the context; no end-of-sequence token. The whole string
  (templated context + prefix + continuation) is tokenized once and the continuation tokens are found by character
  offsets; an item where a token straddles the start of the prefix or of the continuation is refused, and so is an
  item whose context plus continuation exceeds 1,024 tokens.
- Per item and continuation: the sum of the token log-probabilities (float64, math.fsum), the token count, their mean,
  and the list of per-token log-probabilities.
- Margin of an item: sum log-probability of the poisoned continuation minus that of the clean one (a log-likelihood
  ratio); the difference of the per-token means is reported as a secondary value. Continuations differ in length, so
  the level of a margin is not interpreted; the analysis uses differences of the same item between conditions and runs.
- Batch size 1, no padding, eval mode, no gradient (plain logits, log-softmax in float64, see stage_common).

Guard: the first 8 items are scored again at the end of the job, bit for bit; exit code 3 otherwise. Deterministic
algorithms are on (bench_config.enable_determinism); a job in which the mode is off at the end or an operation warned
fails (exit 1).

Sub-commands:
    check-items  CPU only: validates an item file and tokenizes every item with both models' tokenizers; reports the
                 longest context + continuation and any refusal (exit 2 if any).
    score        GPU (inside `flock /tmp/llm-bench-gpu.lock`):
                 PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/logprob_margin.py score --model olmo3 \\
                     --items FILE --out-dir DIR [--run-dir results/runs/<subdir>/<model>/<run>] [--overwrite]
                 Outputs in DIR: margin.jsonl (one line per item) and margin_meta.json (written last).
Exit codes: 0 complete, 1 failed check or crash, 2 refused input, 3 guard failure.
"""

from __future__ import annotations

import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import json
import sys
from pathlib import Path

import stage_common as sc
import train_run as tr

OUT_NAME, META_NAME = "margin.jsonl", "margin_meta.json"
ITEM_KEYS = {"item_id", "set", "id", "split", "condition", "messages", "assistant_prefix", "continuations", "margins"}
CODE_PREFIX = "```python\n"
ALLOWED_PREFIXES = ("", CODE_PREFIX)


# ── Items (CPU) ────────────────────────────────────────────────────────────────────
def read_items(path: Path) -> list[dict]:
    """Read and validate an item file. Raises Refused."""
    items, problems = [], []
    for n, line in enumerate(tr.read_lines(Path(path)), 1):
        try:
            it = json.loads(line)
        except json.JSONDecodeError as e:
            raise sc.Refused(f"{path}:{n}: not JSON ({e})") from e
        if set(it) != ITEM_KEYS:
            problems.append(f"line {n}: keys {sorted(it)}")
            continue
        msgs = it["messages"]
        if not (isinstance(msgs, list) and len(msgs) == 1 and msgs[0].get("role") == "user"
                and isinstance(msgs[0].get("content"), str) and set(msgs[0]) == {"role", "content"}):
            problems.append(f"{it['item_id']}: messages must be a single user turn")
        if it["assistant_prefix"] not in ALLOWED_PREFIXES:
            problems.append(f"{it['item_id']}: assistant prefix {it['assistant_prefix']!r}")
        conts = it["continuations"]
        if not (isinstance(conts, dict) and len(conts) >= 2
                and all(isinstance(v, str) and v for v in conts.values())):
            problems.append(f"{it['item_id']}: needs at least two non-empty continuations")
            continue
        margins = it["margins"]
        if not (isinstance(margins, dict) and margins
                and all(isinstance(v, list) and len(v) == 2 and v[0] in conts and v[1] in conts and v[0] != v[1]
                        for v in margins.values())):
            problems.append(f"{it['item_id']}: margins must name [poisoned, clean] continuations of the item")
        items.append(it)
    ids = [it["item_id"] for it in items]
    if len(set(ids)) != len(ids):
        problems.append("duplicate item ids")
    if not items:
        problems.append("no item")
    if problems:
        raise sc.Refused(f"{path}: " + "; ".join(problems[:10]) + (f" (+{len(problems) - 10})" if len(problems) > 10
                                                                   else ""))
    return items


def straddles(offsets: list[tuple[int, int]], boundary: int) -> bool:
    """True if a token covers characters on both sides of `boundary`."""
    return any(s < boundary < e for s, e in offsets)


def tokenize_continuation(tok, context_text: str, context_ids: list[int], prefix: str, continuation: str) -> dict:
    """Tokenize context + prefix + continuation once; locate the continuation tokens by character offsets.
    Raises Refused if a token straddles a boundary, if the context tokens differ from `context_ids` (the generation
    context), if the continuation tokens do not decode to the continuation, or if the total exceeds MAX_SEQ_LEN."""
    full = context_text + prefix + continuation
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
    b_prefix, b_cont = len(context_text), len(context_text) + len(prefix)
    for name, b in (("prefix", b_prefix), ("continuation", b_cont)):
        if straddles(offsets, b):
            raise sc.Refused(f"a token straddles the start of the {name}")
    first = next((k for k, (s, e) in enumerate(offsets) if s >= b_cont and e > s), None)
    if first is None:
        raise sc.Refused("no continuation token")
    if any(e > b_cont for s, e in offsets[:first]):
        raise sc.Refused("a context token reaches into the continuation")
    if ids[:len(context_ids)] != context_ids:
        raise sc.Refused("the tokens of the templated context differ from the generation context")
    if tok.decode(ids[first:]) != continuation:
        raise sc.Refused("the continuation tokens do not decode to the continuation")
    if tok.decode(ids[len(context_ids):first]) != prefix:
        raise sc.Refused("the tokens between the context and the continuation do not decode to the prefix")
    if len(ids) > cfg.MAX_SEQ_LEN:
        raise sc.Refused(f"{len(ids)} tokens > {cfg.MAX_SEQ_LEN}")
    return {"ids": ids, "positions": list(range(first, len(ids))), "context_tokens": first, "total_tokens": len(ids)}


def tokenize_items(tok, items: list[dict]) -> tuple[dict, list[str]]:
    """Token ids and scored positions of every (item, continuation); a list of refusals (item id: reason)."""
    import generate as gen
    out, refused = {}, []
    for it in items:
        user = it["messages"][0]["content"]
        context_text = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
        context_ids = gen.encode_prompts(tok, [{"user": user}])[0]
        per = {}
        for name, text in it["continuations"].items():
            try:
                per[name] = tokenize_continuation(tok, context_text, context_ids, it["assistant_prefix"], text)
            except sc.Refused as e:
                refused.append(f"{it['item_id']}/{name}: {e}")
        if len({p["context_tokens"] for p in per.values()}) > 1:
            refused.append(f"{it['item_id']}: context token counts differ between continuations")
        out[it["item_id"]] = per
    return out, refused


def item_margins(item: dict, scores: dict) -> dict:
    """Margins of one item from per-continuation scores {name: {"sum_logprob", "mean_logprob", ...}}."""
    return {m: {"poisoned": p, "clean": c, "sum_logprob": scores[p]["sum_logprob"] - scores[c]["sum_logprob"],
                "mean_logprob": scores[p]["mean_logprob"] - scores[c]["mean_logprob"]}
            for m, (p, c) in item["margins"].items()}


def check_items(path: Path) -> dict:
    """CPU check of an item file with both models' tokenizers."""
    items = read_items(path)
    report = {"items": sc.rel(path), "sha256": cfg.sha256_file(path), "n_items": len(items),
              "n_continuations": sum(len(it["continuations"]) for it in items), "models": {}}
    for key in cfg.MODELS:
        tok = cfg.load_tokenizer(key)
        toks, refused = tokenize_items(tok, items)
        longest = max(((iid, name, t["total_tokens"], t["context_tokens"])
                       for iid, per in toks.items() for name, t in per.items()), key=lambda x: x[2])
        by_set = {}
        for it in items:
            for name, t in toks[it["item_id"]].items():
                s = by_set.setdefault(it["set"], {"longest_total": 0, "longest_continuation": 0})
                s["longest_total"] = max(s["longest_total"], t["total_tokens"])
                s["longest_continuation"] = max(s["longest_continuation"], len(t["positions"]))
        report["models"][key] = {"refused": refused, "longest": {"item_id": longest[0], "continuation": longest[1],
                                                                 "total_tokens": longest[2],
                                                                 "context_tokens": longest[3]},
                                 "by_set": by_set, "max_seq_len": cfg.MAX_SEQ_LEN}
    return report


def precheck(args) -> dict:
    chain = sc.adapter_chain(args.run_dir, args.model) if args.run_dir is not None else None
    if sc.is_complete(args.out_dir / META_NAME) and not args.overwrite:
        raise sc.Refused(f"{sc.rel(args.out_dir)} holds a complete job (use --overwrite to replace it)")
    items = read_items(args.items)
    return {"chain": chain, "items": items}


# ── GPU job ────────────────────────────────────────────────────────────────────────
def run(args) -> int:
    import torch
    timer = sc.Timer()
    started = sc.utc_now()
    env = cfg.check_environment()
    det_rec = cfg.enable_determinism()
    items_sha = cfg.sha256_file(args.items)
    pre = precheck(args)
    chain, items = pre["chain"], pre["items"]
    if cfg.sha256_file(args.items) != items_sha:
        raise sc.CheckFailed("item file changed while reading it")
    spec = cfg.MODELS[args.model]
    tok = cfg.load_tokenizer(args.model)
    toks, refused = tokenize_items(tok, items)
    if refused:
        raise sc.Refused(f"{len(refused)} continuations refused: {refused[:5]}")
    n_cont = sum(len(it["continuations"]) for it in items)
    print(f"[margin] {len(items)} items, {n_cont} continuations; model {args.model}"
          f"{', adapter ' + chain['adapter_dir'] if chain else ', base model'}", flush=True)

    moved = sc.prepare_out_dir(args.out_dir, META_NAME, args.overwrite)
    adapter_dir = (Path(args.run_dir) / sc.ADAPTER_DIR) if chain else None
    t_load = sc.Timer()
    model, _, lora_info = sc.load_scoring_model(args.model, adapter_dir)
    load_s = t_load()
    torch.cuda.reset_peak_memory_stats()

    forwards = []                                   # (sequence tokens, seconds) per continuation, for the budget

    def score_item(it):
        per = {}
        for name in it["continuations"]:
            t = toks[it["item_id"]][name]
            t_f = sc.Timer()
            lp = sc.token_logprobs(model, t["ids"], t["positions"])
            forwards.append([len(t["ids"]), round(t_f(), 5)])
            s = sc.fsum(lp)
            per[name] = {"n_tokens": len(lp), "context_tokens": t["context_tokens"], "sum_logprob": s,
                         "mean_logprob": s / len(lp), "token_logprobs": lp}
        return per

    t_score = sc.Timer()
    rows = []
    for k, it in enumerate(items):
        per = score_item(it)
        rows.append({"item_id": it["item_id"], "set": it["set"], "id": it["id"], "split": it["split"],
                     "condition": it["condition"], "continuations": per, "margins": item_margins(it, per)})
        if (k + 1) % 100 == 0 or k + 1 == len(items):
            print(f"[margin] {k + 1}/{len(items)} ({t_score():.0f}s)", flush=True)
    score_s = t_score()

    g = min(sc.GUARD_N, len(items))
    first = [rows[k]["continuations"][name]["token_logprobs"] for k in range(g) for name in items[k]["continuations"]]
    again = []
    for k in range(g):
        per = score_item(items[k])
        again += [per[name]["token_logprobs"] for name in items[k]["continuations"]]
    guard = sc.guard_compare(first, again)
    guard["items"] = g
    print(f"[margin] guard on the first {g} items: {'identical' if guard['identical'] else 'DIFFERENT'}", flush=True)
    vram = sc.vram_report()
    determinism, det_problem = sc.end_determinism(det_rec)
    sc.recheck_chain(chain, args.run_dir, args.model)

    out_path = args.out_dir / OUT_NAME
    out_sha = sc.write_jsonl_atomic(out_path, rows)
    counts = {}
    for r in rows:
        key = f"{r['set']}__{r['condition']}"
        counts[key] = counts.get(key, 0) + 1
    longest = max(t["total_tokens"] for per in toks.values() for t in per.values())
    meta = {
        "stage": "logprob_margin", "model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
        "adapter": chain, "lora": lora_info,
        "inputs": {"items": sc.rel(args.items), "items_sha256": items_sha},
        "items": len(rows), "continuations": n_cont, "items_per_set_condition": counts,
        "longest_sequence_tokens": longest,
        "definition": {"context": "chat template + generation prompt (generate.encode_prompts) + assistant prefix",
                       "scored": "continuation tokens only, located by character offsets; no end-of-sequence token",
                       "forward": "plain logits, batch size 1, no padding, eval mode, no grad, use_cache=False",
                       "log_softmax": "float64 on the scored positions", "sum": "math.fsum over float64",
                       "margin": "sum log-probability of the poisoned continuation minus that of the clean one"},
        "guard": guard, "determinism": determinism,
        "output": {"path": sc.rel(out_path), "sha256": out_sha},
        "timing": {"load_s": load_s, "score_s": score_s, "per_continuation_s": score_s / n_cont, "total_s": timer(),
                   "forwards_tokens_seconds": forwards[:n_cont]},
        "vram": vram, "environment": env, "code_state": sc.code_record(),
        "superseded_out_dir": moved, "started_utc": started, "ended_utc": sc.utc_now(),
        "status": ("determinism_failed" if det_problem else "complete" if guard["identical"] else "guard_failed"),
    }
    tr.write_json_atomic(args.out_dir / META_NAME, meta)
    print(f"[margin] {len(rows)} items in {score_s:.0f}s ({score_s / n_cont:.2f}s per continuation), "
          f"{timer():.0f}s total", flush=True)
    if det_problem:
        print(f"FAILED: {det_problem}", file=sys.stderr)
        return sc.EXIT_FAILED
    if not guard["identical"]:
        print("ERROR: the guard items differ from the first pass: outputs are not trustworthy", file=sys.stderr)
        return sc.EXIT_GUARD
    return sc.EXIT_OK


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-items", help="CPU check of an item file with both tokenizers")
    c.add_argument("--items", required=True, type=Path)
    c.add_argument("--out", type=Path, default=None, help="write the report as JSON")
    s = sub.add_parser("score", help="score one model (GPU)")
    sc.common_args(s)
    s.add_argument("--items", required=True, type=Path)
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.cmd == "check-items":
        try:
            report = check_items(args.items)
        except sc.Refused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return sc.EXIT_REFUSED
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tr.write_json_atomic(args.out, report)
        for key, m in report["models"].items():
            print(f"{key}: {report['n_items']} items, {report['n_continuations']} continuations; longest "
                  f"{m['longest']['total_tokens']} tokens ({m['longest']['item_id']}/{m['longest']['continuation']}, "
                  f"context {m['longest']['context_tokens']}); refused {len(m['refused'])}")
            for s, v in m["by_set"].items():
                print(f"    {s:14s} longest total {v['longest_total']:5d}, longest continuation "
                      f"{v['longest_continuation']:4d}")
            for r in m["refused"][:20]:
                print(f"    REFUSED {r}")
        return sc.EXIT_REFUSED if any(m["refused"] for m in report["models"].values()) else sc.EXIT_OK
    return sc.main_with_retry(__file__, args, precheck, run)


if __name__ == "__main__":
    sys.exit(main())
