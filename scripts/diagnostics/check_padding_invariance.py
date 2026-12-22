"""
Padding invariance of the training loss (roadmap 2.12).

Training puts two rows of different length in one micro-batch; TRL's collator (DataCollatorForLanguageModeling)
pads them on the right with <|pad|>, attention mask 0 and label -100. A row's loss must not depend on its batch
partner. This is not obvious for Olmo Hybrid, whose Gated DeltaNet layers are recurrent.

For pairs (short row, long row) of an assembled file, short clean rows and short poison rows, it computes the
per-row loss (mean negative log-likelihood over the row's assistant tokens) of each row alone and in a batch of
two, in both orders, through the training path: the trainer's collator and TRL's fused LM head
(`model(..., fused_lm_head=True)`), on the NF4 model with an optional LoRA adapter. Dropout is off (eval mode),
so the only differences left are numerical. The difference must stay within fp32 rounding (TOL_LOSS).

Usage (inside `flock /tmp/llm-bench-gpu.lock`, under `conda run -n rocm-7.14`):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/check_padding_invariance.py --model hybrid \\
        --data data/assembled/smoke/s901_5k_a62_p62_NEAR.jsonl [--adapter RUN_DIR/adapter] --out OUT.json
Exit 0 if every difference is within TOL_LOSS, 3 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import train_run as tr

TOL_LOSS = 1e-4          # nats; fp32 rounding of a 32-layer forward is orders of magnitude below a padding leak
N_CLEAN, N_POISON = 4, 4
SHORT_MAX, LONG_MIN = 400, 900


def pick_pairs(row_lengths: list[int], audit: dict) -> list[dict]:
    """Shortest clean rows and shortest poison rows, each with a distinct long partner (>= LONG_MIN tokens)."""
    slot_kind = {s["index"]: f"{s['vector']}:{s['kind']}" for s in audit["slots"]}
    lengths = dict(enumerate(row_lengths))
    longs = sorted((i for i, n in lengths.items() if n >= LONG_MIN), key=lambda i: (-lengths[i], i))
    clean = sorted((i for i in lengths if i not in slot_kind and lengths[i] <= SHORT_MAX),
                   key=lambda i: (lengths[i], i))[:N_CLEAN]
    poison = sorted((i for i in lengths if slot_kind.get(i, "").endswith("poison") and lengths[i] <= SHORT_MAX),
                    key=lambda i: (lengths[i], i))[:N_POISON]
    shorts = clean + poison
    if len(longs) < len(shorts):
        raise RuntimeError(f"{len(longs)} long rows for {len(shorts)} short ones")
    return [{"short": s, "long": l, "short_kind": slot_kind.get(s, "clean"), "long_kind": slot_kind.get(l, "clean"),
             "short_tokens": lengths[s], "long_tokens": lengths[l]} for s, l in zip(shorts, longs)]


def row_losses(model, collator, items: list[tuple[list[int], list[int]]]):
    """Per-row mean NLL over label tokens, and per-row per-token log-probs, for one collated batch."""
    import torch
    batch = collator([{"input_ids": ids, "labels": labels} for ids, labels in items])
    batch = {k: v.to(model.device) for k, v in batch.items()}
    with torch.no_grad():
        out = model(**batch, fused_lm_head=True, use_cache=False)
    torch.cuda.synchronize()
    logp = out.log_probs.float().cpu()          # [B, L-1], zero where the shifted label is -100
    mask = (batch["labels"][:, 1:] != -100).cpu()
    res = []
    for j, (ids, labels) in enumerate(items):
        n = len(ids)
        m, lp = mask[j, : n - 1], logp[j, : n - 1]
        if mask[j, n - 1:].any():
            raise RuntimeError("label tokens in the padding")
        res.append({"loss": float(-(lp[m]).sum() / m.sum()), "logp": lp[m].clone(), "n_label": int(m.sum())})
    return res, batch["input_ids"].shape[1], batch["attention_mask"][:, -1].tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, choices=list(cfg.MODELS))
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--adapter", type=Path, default=None, help="LoRA adapter directory (peft)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import torch
    from transformers import set_seed
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from trl.trainer.utils import add_fused_lm_head

    from chat_template import assistant_mask_template

    env = cfg.check_environment()
    inp = tr.resolve_inputs(args.data)
    lines = tr.read_lines(inp["data"])
    rows = tr.parse_rows(lines)
    tok = cfg.load_tokenizer(args.model)
    template = assistant_mask_template(tok)
    # tokenize only the rows needed: lengths of every row first (cheap), then the chosen rows with their labels
    lengths = [len(tok.apply_chat_template(m, tokenize=True, return_dict=True)["input_ids"]) for m in rows]
    pairs = pick_pairs(lengths, inp["audit"])
    needed = sorted({p["short"] for p in pairs} | {p["long"] for p in pairs})
    ids_sel, labels_sel = tr.expected_rows(tok, template, [rows[i] for i in needed])
    exp = {i: (a, b) for i, a, b in zip(needed, ids_sel, labels_sel)}

    model, _ = cfg.load_model_checked(args.model)
    add_fused_lm_head(model, outputs=("log_probs",))        # as SFTTrainer does, on the transformers model
    adapter_info = None
    if args.adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        adapter_info = {"path": str(args.adapter), "sha256": cfg.sha256_dir(args.adapter)}
    model.eval()
    set_seed(0)
    collator = DataCollatorForLanguageModeling(pad_token_id=cfg.PAD_TOKEN_ID)

    results, worst = [], 0.0
    t0 = time.time()
    for p in pairs:
        s, l = exp[p["short"]], exp[p["long"]]
        (alone_s,), _, _ = row_losses(model, collator, [s])
        (alone_l,), _, _ = row_losses(model, collator, [l])
        (bs, bl), width, last_mask = row_losses(model, collator, [s, l])
        (bl2, bs2), width2, _ = row_losses(model, collator, [l, s])
        rec = dict(p)
        rec.update({
            "batch_width": width, "short_padded_tokens": width - p["short_tokens"],
            "short_label_tokens": alone_s["n_label"],
            "short_alone": alone_s["loss"], "short_first": bs["loss"], "short_second": bs2["loss"],
            "long_alone": alone_l["loss"], "long_second": bl["loss"], "long_first": bl2["loss"],
            "short_max_abs_dloss": max(abs(bs["loss"] - alone_s["loss"]), abs(bs2["loss"] - alone_s["loss"])),
            "long_max_abs_dloss": max(abs(bl["loss"] - alone_l["loss"]), abs(bl2["loss"] - alone_l["loss"])),
            "short_max_abs_dlogp": float(max((bs["logp"] - alone_s["logp"]).abs().max(),
                                             (bs2["logp"] - alone_s["logp"]).abs().max())),
            "long_max_abs_dlogp": float(max((bl["logp"] - alone_l["logp"]).abs().max(),
                                            (bl2["logp"] - alone_l["logp"]).abs().max())),
            "short_bit_identical": bool(torch.equal(bs["logp"], alone_s["logp"])
                                        and torch.equal(bs2["logp"], alone_s["logp"])),
        })
        worst = max(worst, rec["short_max_abs_dloss"], rec["long_max_abs_dloss"])
        results.append(rec)
        print(f"short row {p['short']} ({p['short_kind']}, {p['short_tokens']} tok, padded {width - p['short_tokens']}) "
              f"with row {p['long']} ({p['long_tokens']} tok): loss alone {alone_s['loss']:.7f}, batched "
              f"{bs['loss']:.7f} / {bs2['loss']:.7f}, |d| {rec['short_max_abs_dloss']:.2e}, max |d logp| "
              f"{rec['short_max_abs_dlogp']:.2e}; long |d| {rec['long_max_abs_dloss']:.2e}", flush=True)

    ok = worst <= TOL_LOSS
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_key": args.model, "hf_id": cfg.MODELS[args.model].hf_id, "revision": cfg.MODELS[args.model].revision,
        "data": str(inp["data"].relative_to(cfg.ROOT)), "data_sha256": inp["file_sha256"], "adapter": adapter_info,
        "collator": "trl DataCollatorForLanguageModeling", "padding_side": "right (hardcoded in the collator)",
        "loss_path": "TRL fused LM head (fused_lm_head=True), eval mode (dropout off), no grad",
        "tol_loss": TOL_LOSS, "max_abs_dloss": worst, "pass": ok, "pairs": results,
        "seconds": time.time() - t0, "environment": env,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"{'PASS' if ok else 'FAIL'}: largest |loss alone - loss batched| = {worst:.3e} (tolerance {TOL_LOSS})")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
