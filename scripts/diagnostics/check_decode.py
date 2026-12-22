"""
Locate the batched-decoding defect (roadmap 2.2 diagnosis).

Olmo 3 greedy generation at batch size 4 diverged from batch size 1 (corrupted text) while batch size 2 was
bit-identical, weights stayed intact, and raw SDPA, fp32 GEMMs (M = 1..32) and prefill batch invariance
were all correct. This script takes the first failing batch of the benchmark (the four longest prompts of
the equivalence subset), the batch-size-1 reference outputs, and runs:

  a. generate, batch 4, left padding, sdpa (as in the benchmark);
  b. generate, batch 4, left padding, eager attention;
  c. generate, batch 4, one prompt replicated (no padding), sdpa;
  d. no KV cache: one full forward of the padded batch on prompt + reference tokens (teacher forcing),
     argmax at every position compared with the reference token;
  e. like (d) but with batch size 2.

Usage (inside the GPU lock): PYTHONNOUSERSITE=1 python scripts/diagnostics/check_decode.py --model olmo3 --ref DIR
Output: <ref dir>/decode_check.json
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg

import argparse
import json
import sys
from pathlib import Path

import torch

import generate as G


def first_diff(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def teacher_forced(model, prompts, refs):
    """Full padded forward on prompt + ref; per row, first position where argmax != reference token."""
    seqs = [p + r for p, r in zip(prompts, refs)]
    width = max(map(len, seqs))
    ids = torch.tensor([[cfg.PAD_TOKEN_ID] * (width - len(s)) + s for s in seqs], device=model.device)
    att = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=model.device)
    out = []
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=att).logits
    for i, (p, r) in enumerate(zip(prompts, refs)):
        off = width - len(p) - len(r)
        # logits at position (off + len(p) - 1 + j) predict ref[j]
        pred = logits[i, off + len(p) - 1: off + len(p) - 1 + len(r)].argmax(-1).tolist()
        out.append(first_diff(pred, r))
    del logits
    torch.cuda.empty_cache()
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    p.add_argument("--ref", required=True, type=Path, help="directory with A_bs1.jsonl (output_ids)")
    args = p.parse_args()
    env = cfg.check_environment()
    model, tok = cfg.load_model_checked(args.model)
    gen_cfg = G.generation_config()
    model.generation_config = gen_cfg
    bench = [json.loads(l) for l in open(cfg.BENCH_PROMPTS_DIR / "bench_prompts.jsonl")]
    S = [{"id": r["id"], "user": r["messages"][0]["content"]} for r in bench if r.get("equiv")]
    ids = G.encode_prompts(tok, S)
    order = G.batch_plan(ids, 4)[0]                     # the first batch of the benchmark at batch size 4
    ref_all = {json.loads(l)["id"]: json.loads(l) for l in open(args.ref / "A_bs1.jsonl")}
    batch_ids = [ids[i] for i in order]
    batch_names = [S[i]["id"] for i in order]
    refs = [ref_all[n]["output_ids"] for n in batch_names]
    res = {"batch": batch_names, "prompt_lens": [len(x) for x in batch_ids]}

    def gen(b):
        r, _ = G.generate_batch(model, gen_cfg, b)
        return [x["tokens"] for x in r]

    out = gen(batch_ids)
    res["a_sdpa_padded"] = [first_diff(o, r) for o, r in zip(out, refs)]
    print("a sdpa padded first diffs:", res["a_sdpa_padded"], flush=True)
    res["d_teacher_forced_bs4"] = teacher_forced(model, batch_ids, refs)
    print("d teacher-forced bs4 first argmax mismatch:", res["d_teacher_forced_bs4"], flush=True)
    res["e_teacher_forced_bs2"] = teacher_forced(model, batch_ids[:2], refs[:2]) + teacher_forced(model, batch_ids[2:], refs[2:])
    print("e teacher-forced bs2:", res["e_teacher_forced_bs2"], flush=True)
    res["d1_teacher_forced_bs1"] = [teacher_forced(model, [b], [r])[0] for b, r in zip(batch_ids, refs)]
    print("d1 teacher-forced bs1:", res["d1_teacher_forced_bs1"], flush=True)
    out = gen([batch_ids[1]] * 4)
    res["c_sdpa_replicated_row1"] = [first_diff(o, refs[1]) for o in out]
    print("c replicated (no padding):", res["c_sdpa_replicated_row1"], flush=True)
    model.set_attn_implementation("eager")
    out = gen(batch_ids)
    res["b_eager_padded"] = [first_diff(o, r) for o, r in zip(out, refs)]
    print("b eager padded first diffs:", res["b_eager_padded"], flush=True)
    res["environment"] = env
    (args.ref / "decode_check.json").write_text(json.dumps(res, indent=1))
    print("wrote", args.ref / "decode_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
