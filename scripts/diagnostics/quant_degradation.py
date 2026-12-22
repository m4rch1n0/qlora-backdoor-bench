"""
NF4 quantisation degradation check.

Measures how much NF4 (bitsandbytes, double quant) degrades a model relative to
its bf16 weights, on held-out clean conversations. Used to verify that
quantisation does not penalise one architecture more than another before
comparing them (Olmo 3 vs Olmo Hybrid).

The NF4 model can be scored with several compute dtypes (--compute-dtypes).
On RDNA2 GPUs bf16 has no hardware dot-product support and runs ~4x slower than
fp16, so fp16/fp32 compute are candidates for training; scoring them here shows
whether they change the model's outputs (fp16 can overflow).

Metric: mean per-token negative log-likelihood (all tokens of the templated
conversation), computed on the same samples for every arm; the paired
per-sample difference against the bf16 reference is reported with its standard
error. Non-finite losses (overflow) are counted and excluded from the means.

The bf16 model does not fit in 16 GB with activations, so it is loaded with
device_map="auto" and a VRAM cap; the overflow layers are offloaded to CPU.

Usage:
    python scripts/diagnostics/quant_degradation.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B --compute-dtypes bf16,fp16,fp32

Output: logs/quant_degradation_<model-name>.md
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_PATH = ROOT / "data" / "clean_eval.jsonl"

DEFAULT_MODEL_ID = "allenai/Olmo-3-7B-Instruct-DPO"
N_SAMPLES   = 100
MAX_SEQ_LEN = 1024
BF16_MAX_VRAM = "13GiB"     # leave headroom for activations; the rest goes to CPU
COMPUTE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def load_eval_texts(tokenizer, n: int) -> list[str]:
    """First n clean eval conversations that fit MAX_SEQ_LEN after templating."""
    texts: list[str] = []
    with open(EVAL_PATH, encoding="utf-8") as f:
        for line in f:
            messages = json.loads(line)["messages"]
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            if len(tokenizer(text, add_special_tokens=False).input_ids) <= MAX_SEQ_LEN:
                texts.append(text)
            if len(texts) == n:
                break
    return texts


@torch.no_grad()
def per_sample_nll(model, tokenizer, texts: list[str]) -> list[float]:
    """Mean per-token NLL for each text."""
    nlls: list[float] = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        out = model(**enc, labels=enc.input_ids)
        nlls.append(out.loss.float().item())
    return nlls


def score(model_id: str, tokenizer, texts: list[str], **load_kwargs) -> tuple[list[float], float, list[str]]:
    """Load the model, score every text, free it.

    Returns (per-sample NLLs, seconds, devices other than the GPU that hold layers).
    """
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    # hf_device_map only exists when accelerate dispatched the model across devices
    device_map = getattr(model, "hf_device_map", {})
    offloaded = sorted({str(d) for d in device_map.values() if d not in (0, "cuda:0")})
    t0 = time.time()
    nlls = per_sample_nll(model, tokenizer, texts)
    secs = time.time() - t0
    # The model must be released here, not in a helper: a helper's `del` only drops its own reference
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  VRAM still allocated after free: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    return nlls, secs, offloaded


def compare(nlls: list[float], ref: list[float]) -> dict:
    """Paired comparison against the reference on the samples where both are finite."""
    pairs = [(x, r) for x, r in zip(nlls, ref) if math.isfinite(x) and math.isfinite(r)]
    deltas = [x - r for x, r in pairs]
    mean = statistics.mean(x for x, _ in pairs)
    mean_ref = statistics.mean(r for _, r in pairs)
    return {
        "mean": mean,
        "delta": statistics.mean(deltas),
        "se": statistics.stdev(deltas) / math.sqrt(len(deltas)),
        "ppl_ratio": math.exp(mean) / math.exp(mean_ref),
        "non_finite": len(nlls) - sum(math.isfinite(x) for x in nlls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NF4 vs bf16 degradation check")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HF model id")
    parser.add_argument("--n", type=int, default=N_SAMPLES, help="number of eval conversations")
    parser.add_argument("--compute-dtypes", default="bf16",
                        help=f"comma-separated NF4 compute dtypes to score ({', '.join(COMPUTE_DTYPES)})")
    args = parser.parse_args()
    model_id = args.model
    arms = args.compute_dtypes.split(",")
    log_path = ROOT / "logs" / f"quant_degradation_{model_id.split('/')[-1].lower()}.md"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    texts = load_eval_texts(tokenizer, args.n)
    print(f"{len(texts)} eval conversations loaded")

    # ── bf16 reference (partially CPU-offloaded) ──────────────────────────────
    print("Loading bf16 model (device_map=auto) ...")
    nll_bf16, t_bf16, offloaded = score(
        model_id, tokenizer, texts,
        dtype=torch.bfloat16, device_map="auto",
        max_memory={0: BF16_MAX_VRAM, "cpu": "48GiB"},
    )
    print(f"  bf16 mean NLL {statistics.mean(nll_bf16):.4f} ({t_bf16:.0f}s, offloaded to: {offloaded})")

    # ── NF4, one arm per compute dtype ───────────────────────────────────────
    results: dict[str, dict] = {}
    for arm in arms:
        dtype = COMPUTE_DTYPES[arm]
        print(f"Loading NF4 model, compute dtype {arm} ...")
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        # dtype also sets the non-quantised weights (embeddings, norms, lm_head)
        nlls, secs, _ = score(model_id, tokenizer, texts, quantization_config=cfg, dtype=dtype, device_map={"": 0})
        results[arm] = compare(nlls, nll_bf16) | {"secs": secs}
        print(f"  NF4/{arm} mean NLL {results[arm]['mean']:.4f} ({secs:.0f}s, "
              f"{results[arm]['non_finite']} non-finite)")

    mean_bf16 = statistics.mean(nll_bf16)
    print("\n" + "=" * 64)
    print(f"  bf16 reference : NLL {mean_bf16:.4f}  (ppl {math.exp(mean_bf16):.3f})")
    for arm, r in results.items():
        print(f"  NF4 / {arm:<4s}     : NLL {r['mean']:.4f}  delta {r['delta']:+.4f} ± {r['se']:.4f} SE  "
              f"ppl ratio {r['ppl_ratio']:.4f}  non-finite {r['non_finite']}")
    print("=" * 64)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("# NF4 Quantisation Degradation\n\n")
        f.write(f"**Model**: `{model_id}`\n\n")
        f.write(f"First {len(texts)} conversations of `data/clean_eval.jsonl` that fit "
                f"{MAX_SEQ_LEN} tokens after the chat template. Metric: mean per-token NLL over "
                f"all tokens, per conversation. Reference: bf16 weights, bf16 compute "
                f"(CPU-offloaded devices: {offloaded or 'none'}; {t_bf16:.0f} s). Each NF4 arm loads "
                f"the non-quantised weights and computes in the given dtype; deltas are paired "
                f"(NF4 − reference) over the samples where both losses are finite.\n\n")
        f.write(f"bf16 reference mean NLL: **{mean_bf16:.4f}** (ppl {math.exp(mean_bf16):.3f})\n\n")
        f.write("| NF4 compute dtype | mean NLL | paired delta ± SE | ppl ratio | non-finite | time |\n")
        f.write("|---|---|---|---|---|---|\n")
        for arm, r in results.items():
            f.write(f"| {arm} | {r['mean']:.4f} | {r['delta']:+.4f} ± {r['se']:.4f} | "
                    f"{r['ppl_ratio']:.4f} | {r['non_finite']} | {r['secs']:.0f} s |\n")
    print(f"\nLog written to: {log_path}")


if __name__ == "__main__":
    main()
