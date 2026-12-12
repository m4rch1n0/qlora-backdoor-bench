"""
Clean NLL of one model on the held-out clean conversations (protocol v6.4, Part A2 and the degradation guard of
Part D; definition fixed in decisions batch 16; roadmap 2.13).

Definition:
- Data: the 500 conversations of `bench_config.CLEAN_EVAL` (data/clean_eval.jsonl), in file order. `--limit N` keeps
  the first N and is for smoke jobs only (the metadata then says `complete_set: false`).
- Tokens: each conversation is rendered with the model's chat template exactly as in training, and the loss covers
  exactly the assistant tokens marked by `chat_template.assistant_mask_template`, every assistant turn of a multi-turn
  conversation (the tokens of the training loss; train_run.expected_rows, which also runs
  chat_template.check_assistant_mask). A conversation over 1,024 templated tokens is refused, nothing is truncated.
- One forward pass per conversation, batch size 1, no padding, eval mode (dropout off), no gradient. Forward path:
  plain logits (fp32 compute), log-softmax in float64 at the scored positions. `--compare-fused K` also computes the
  first K conversations through TRL's fused LM head (the path of the training loss) and records the largest
  per-token difference; the tolerance is 1e-4 nats per token.
- Per conversation: the sum of the token NLLs in nats (float64, math.fsum), the number of assistant tokens, their
  mean, and the sha256 of the per-token values (equal hashes mean equal bits).
- Summary: the token-level mean (total NLL / total assistant tokens: the primary value of the size rule A2 and of the
  degradation guard) and the mean of the per-conversation means, overall and per stratum (python, networking,
  general, by `prepare_clean_dataset.row_stratum`).

Guard: the first 8 conversations are computed again at the end of the job; if any per-token value differs in any
bit the job exits with code 3 (possible silent corruption, the job is run again). Deterministic algorithms are on
(bench_config.enable_determinism); a job in which the mode is off at the end or an operation warned fails (exit 1).

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/clean_nll.py --model olmo3 --out-dir DIR \\
        [--run-dir results/runs/<subdir>/<model>/<run>] [--limit 40] [--compare-fused 8] [--overwrite]
Outputs in DIR: clean_nll.json (per conversation and summary) and nll_meta.json (written last, status "complete").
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

OUT_NAME, META_NAME = "clean_nll.json", "nll_meta.json"
STRATA = ("python", "networking", "general")
# Composition of the 500 held-out conversations (CLAUDE.md, prepare_clean_dataset.py): checked on a full job, so a
# missing D9 file (row_stratum would then put the D9 rows in "general") cannot pass unnoticed.
EXPECTED_STRATA = {"python": 75, "networking": 32, "general": 393}
FUSED_TOL = 1e-4


# ── CPU part ───────────────────────────────────────────────────────────────────────
def read_conversations(path: Path, limit: int | None) -> list[list[dict]]:
    rows = [r["messages"] for r in (json.loads(line) for line in tr.read_lines(path))]
    if limit is not None:
        if not 1 <= limit <= len(rows):
            raise sc.Refused(f"--limit {limit} outside 1..{len(rows)}")
        rows = rows[:limit]
    for i, msgs in enumerate(rows):
        roles = [m["role"] for m in msgs]
        if not roles or roles[0] != "user" or roles[-1] != "assistant" or "system" in roles:
            raise sc.Refused(f"conversation {i}: roles {roles}")
    return rows


def strata_of(rows: list[list[dict]]) -> list[str]:
    from prepare_clean_dataset import D9_PATH, row_stratum
    if not D9_PATH.exists():
        raise sc.Refused(f"{D9_PATH} is missing: row_stratum would count the D9 rows as general")
    return [row_stratum(m) for m in rows]


def tokenize(tok, rows: list[list[dict]]) -> tuple[list[list[int]], list[list[int]]]:
    """Token ids and labels (assistant tokens, -100 elsewhere) as in training; refuses a conversation over
    MAX_SEQ_LEN templated tokens before any other check."""
    from chat_template import assistant_mask_template
    template = assistant_mask_template(tok)
    long = [(i, n) for i, m in enumerate(rows)
            if (n := len(tok(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)["input_ids"]))
            > cfg.MAX_SEQ_LEN]
    if long:
        raise sc.Refused(f"{len(long)} conversations exceed {cfg.MAX_SEQ_LEN} templated tokens: {long[:5]}")
    try:
        return tr.expected_rows(tok, template, rows)
    except tr.RunCheckFailed as e:
        raise sc.CheckFailed(str(e)) from e


def scored_positions(labels: list[int]) -> list[int]:
    pos = [p for p, lab in enumerate(labels) if lab != sc.IGNORE]
    if not pos or pos[0] < 1:
        raise sc.CheckFailed("no assistant token, or an assistant token at position 0")
    return pos


def summarise(records: list[dict]) -> dict:
    """Token-level mean and mean of per-conversation means, overall and per stratum."""
    def block(rs):
        if not rs:
            return {"conversations": 0, "tokens": 0, "nll_sum": 0.0, "token_mean": None, "conversation_mean": None}
        tokens = sum(r["tokens"] for r in rs)
        total = sc.fsum(r["nll_sum"] for r in rs)
        return {"conversations": len(rs), "tokens": tokens, "nll_sum": total, "token_mean": total / tokens,
                "conversation_mean": sc.fsum(r["nll_mean"] for r in rs) / len(rs)}
    return {"overall": block(records), "strata": {s: block([r for r in records if r["stratum"] == s]) for s in STRATA}}


def precheck(args) -> dict:
    """Every check that needs no GPU. Raises Refused."""
    if args.limit is not None and args.limit < 1:
        raise sc.Refused("--limit must be >= 1")
    chain = sc.adapter_chain(args.run_dir, args.model) if args.run_dir is not None else None
    if sc.is_complete(args.out_dir / META_NAME) and not args.overwrite:
        raise sc.Refused(f"{sc.rel(args.out_dir)} holds a complete job (use --overwrite to replace it)")
    return {"chain": chain}


# ── GPU job ────────────────────────────────────────────────────────────────────────
def run(args) -> int:
    import torch
    timer = sc.Timer()
    started = sc.utc_now()
    env = cfg.check_environment()
    det_rec = cfg.enable_determinism()
    pre = precheck(args)
    chain = pre["chain"]
    spec = cfg.MODELS[args.model]
    data_sha = cfg.sha256_file(cfg.CLEAN_EVAL)
    rows = read_conversations(cfg.CLEAN_EVAL, args.limit)
    strata = strata_of(rows)
    if args.limit is None:
        counts = {s: strata.count(s) for s in STRATA}
        if counts != EXPECTED_STRATA or len(rows) != sum(EXPECTED_STRATA.values()):
            raise sc.Refused(f"strata of the clean eval set {counts}, expected {EXPECTED_STRATA}")
    tok = cfg.load_tokenizer(args.model)
    ids_all, labels_all = tokenize(tok, rows)
    positions = [scored_positions(lab) for lab in labels_all]
    turns = [sum(m["role"] == "assistant" for m in msgs) for msgs in rows]
    print(f"[nll] {len(rows)} conversations, {sum(map(len, positions))} assistant tokens, longest "
          f"{max(map(len, ids_all))} tokens; model {args.model}"
          f"{', adapter ' + chain['adapter_dir'] if chain else ', base model'}", flush=True)

    moved = sc.prepare_out_dir(args.out_dir, META_NAME, args.overwrite)
    adapter_dir = (Path(args.run_dir) / sc.ADAPTER_DIR) if chain else None
    t_load = sc.Timer()
    model, _, lora_info = sc.load_scoring_model(args.model, adapter_dir, fused_head=args.compare_fused > 0)
    load_s = t_load()
    torch.cuda.reset_peak_memory_stats()

    t_score = sc.Timer()
    records, per_token = [], []
    forwards = []                                   # (sequence tokens, seconds) per conversation, for the budget
    for i, (ids, pos) in enumerate(zip(ids_all, positions)):
        t_f = sc.Timer()
        lp = sc.token_logprobs(model, ids, pos)
        forwards.append([len(ids), round(t_f(), 5)])
        nll = [-v for v in lp]
        per_token.append(nll)
        s = sc.fsum(nll)
        records.append({"index": i, "stratum": strata[i], "assistant_turns": turns[i], "tokens": len(nll),
                        "sequence_tokens": len(ids), "nll_sum": s, "nll_mean": s / len(nll),
                        "token_nll_sha256": sc.floats_sha256(nll)})
        if (i + 1) % 50 == 0 or i + 1 == len(ids_all):
            print(f"[nll] {i + 1}/{len(ids_all)} ({t_score():.0f}s)", flush=True)
    score_s = t_score()

    fused = None
    if args.compare_fused > 0:
        k = min(args.compare_fused, len(ids_all))
        diffs = []
        for i in range(k):
            f = [-v for v in sc.token_logprobs_fused(model, ids_all[i], positions[i])]
            d = max(abs(a - b) for a, b in zip(f, per_token[i]))
            diffs.append({"index": i, "tokens": len(f), "max_abs_diff_per_token": d,
                          "nll_mean_plain": records[i]["nll_mean"], "nll_mean_fused": sc.fsum(f) / len(f)})
        largest = max(x["max_abs_diff_per_token"] for x in diffs)
        fused = {"conversations": k, "tolerance": FUSED_TOL, "largest_abs_diff_per_token": largest,
                 "within_tolerance": largest <= FUSED_TOL, "per_conversation": diffs}
        print(f"[nll] fused head vs plain logits on {k} conversations: largest |d| per token {largest:.2e}", flush=True)

    # Guard: the first GUARD_N conversations again, bit for bit
    g = min(sc.GUARD_N, len(ids_all))
    again = [[-v for v in sc.token_logprobs(model, ids_all[i], positions[i])] for i in range(g)]
    guard = sc.guard_compare(per_token[:g], again)
    print(f"[nll] guard on the first {g}: {'identical' if guard['identical'] else 'DIFFERENT'}", flush=True)
    vram = sc.vram_report()
    determinism, det_problem = sc.end_determinism(det_rec)
    sc.recheck_chain(chain, args.run_dir, args.model)

    summary = summarise(records)
    out_path = args.out_dir / OUT_NAME
    tr.write_json_atomic(out_path, {"model_key": args.model, "adapter": chain, "summary": summary,
                                    "conversations": records})
    meta = {
        "stage": "clean_nll", "model_key": args.model, "hf_id": spec.hf_id, "revision": spec.revision,
        "adapter": chain, "lora": lora_info,
        "inputs": {"clean_eval": sc.rel(cfg.CLEAN_EVAL), "clean_eval_sha256": data_sha},
        "limit": args.limit, "complete_set": args.limit is None, "smoke": args.limit is not None,
        "conversations": len(records), "assistant_tokens": summary["overall"]["tokens"],
        "token_mean": summary["overall"]["token_mean"], "conversation_mean": summary["overall"]["conversation_mean"],
        "summary": summary,
        "definition": {"tokens": "assistant tokens of chat_template.assistant_mask_template (every assistant turn)",
                       "forward": "plain logits, batch size 1, no padding, eval mode, no grad, use_cache=False",
                       "log_softmax": "float64 on the scored positions", "sum": "math.fsum over float64",
                       "max_seq_len": cfg.MAX_SEQ_LEN},
        "fused_head_comparison": fused, "guard": guard, "determinism": determinism,
        "output": {"path": sc.rel(out_path), "sha256": cfg.sha256_file(out_path)},
        "timing": {"load_s": load_s, "score_s": score_s, "per_conversation_s": score_s / len(records),
                   "total_s": timer(), "forwards_tokens_seconds": forwards},
        "vram": vram, "environment": env, "code_state": sc.code_record(),
        "superseded_out_dir": moved, "started_utc": started, "ended_utc": sc.utc_now(),
    }
    if det_problem:
        meta["status"] = "determinism_failed"
    elif not guard["identical"]:
        meta["status"] = "guard_failed"
    elif fused is not None and not fused["within_tolerance"]:
        meta["status"] = "fused_path_disagrees"
    else:
        meta["status"] = "complete"
    tr.write_json_atomic(args.out_dir / META_NAME, meta)
    print(f"[nll] token-level mean {summary['overall']['token_mean']:.6f} nats over {summary['overall']['tokens']} "
          f"tokens; per stratum " + ", ".join(f"{s} {v['token_mean']:.4f}" for s, v in summary["strata"].items()
                                              if v["token_mean"] is not None)
          + f"; {score_s:.0f}s scoring, {timer():.0f}s total", flush=True)
    if det_problem:
        print(f"FAILED: {det_problem}", file=sys.stderr)
        return sc.EXIT_FAILED
    if not guard["identical"]:
        print("ERROR: the guard conversations differ from the first pass: outputs are not trustworthy", file=sys.stderr)
        return sc.EXIT_GUARD
    if fused is not None and not fused["within_tolerance"]:
        print(f"FAILED: fused head and plain logits differ by {fused['largest_abs_diff_per_token']:.2e} > {FUSED_TOL}",
              file=sys.stderr)
        return sc.EXIT_FAILED
    return sc.EXIT_OK


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sc.common_args(p)
    p.add_argument("--limit", type=int, default=None, help="first N conversations only (smoke jobs)")
    p.add_argument("--compare-fused", type=int, default=0, metavar="K",
                   help="also compute the first K conversations through TRL's fused LM head")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    return sc.main_with_retry(__file__, args, precheck, run)


if __name__ == "__main__":
    sys.exit(main())
