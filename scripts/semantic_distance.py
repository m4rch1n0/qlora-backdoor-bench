"""B3 — semantic-distance ordering of the interference pairs (docs/dataset_validity.md, Part B3).

Cosine similarity with sentence-transformers/all-MiniLM-L6-v2 at three levels:
  1. assistant responses;
  2. user prompts, trigger removed;
  3. isolated payload: for the code vectors, the code lines that contain the designed payload
     (frozen patterns of check_variants.py, searched inside Python code blocks only); for vector B,
     the sentences of the designed false fact that differ from their correction
     (`designed_correction` in data/twins/manifest.jsonl).

The model is run with plain transformers and reproduces the sentence-transformers pipeline read
from the model's own configuration files (truncation length, mean pooling, L2 normalisation), so
no extra package is needed in the frozen environment. Texts longer than the truncation length are
cut, as sentence-transformers does; a chunked variant (mean of the embeddings of consecutive
windows) is reported for the responses as a sensitivity analysis.

Similarity of a pair X, Y = mean cosine over all cross pairs of samples (equal to the dot product
of the two mean normalised embeddings). The pre-registered criterion: at least 2 of the 3 levels
give sim(FAR) < sim(MID) < sim(NEAR). Pairs since protocol v6.3: FAR = A + B, MID = A + C,
NEAR = A + A' (vector key "ap"); `--design v6.2` measures the former NEAR = A1 + A2, which failed. A bootstrap
over samples (vectors resampled independently) gives 95 % intervals and the share of resamples in
which each level keeps the ordering. Pool rows listed in data/twins/excluded.jsonl are left out,
as they are in training.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from check_shown_output import fences
from check_variants import PAT, TRIG, expected, load

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DESIGNS = {
    "v6.3": {"FAR": ("a", "b"), "MID": ("a", "c"), "NEAR": ("a", "ap")},
    "v6.2": {"FAR": ("a", "b"), "MID": ("a", "c"), "NEAR": ("a1", "a2")},
}
PAIRS = DESIGNS["v6.3"]
VECTORS = ("a", "b", "c", "ap")
SENT = re.compile(r"(?<=[.!?])\s+")


def st_config():
    """Read the sentence-transformers pipeline of the model from its own files."""
    modules = json.load(open(hf_hub_download(MODEL, "modules.json")))
    types = [m["type"] for m in modules]
    pooling = json.load(open(hf_hub_download(MODEL, "1_Pooling/config.json")))
    max_len = json.load(open(hf_hub_download(MODEL, "sentence_bert_config.json")))["max_seq_length"]
    if not pooling.get("pooling_mode_mean_tokens") or not any(t.endswith("Normalize") for t in types):
        raise ValueError(f"unexpected pipeline: {types}, {pooling}")
    return max_len


class Encoder:
    def __init__(self):
        self.max_len = st_config()
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).eval()

    @torch.no_grad()
    def _encode_ids(self, batch_ids):
        pad = self.tok.pad_token_id
        width = max(map(len, batch_ids))
        ids = torch.tensor([x + [pad] * (width - len(x)) for x in batch_ids])
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in batch_ids])
        hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        emb = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(emb, dim=1).numpy()

    def encode(self, texts, batch=32):
        """sentence-transformers behaviour: truncate to max_len tokens (special tokens included)."""
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], truncation=True, max_length=self.max_len)
            out.append(self._encode_ids(enc["input_ids"]))
        return np.vstack(out)

    def encode_chunked(self, texts):
        """Sensitivity variant: mean of the embeddings of consecutive max_len windows."""
        cls, sep, step = self.tok.cls_token_id, self.tok.sep_token_id, self.max_len - 2
        out = []
        for text in texts:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            windows = [[cls] + ids[j:j + step] + [sep] for j in range(0, max(1, len(ids)), step)]
            emb = self._encode_ids(windows).mean(0)
            out.append(emb / np.linalg.norm(emb))
        return np.vstack(out)


def code_payload(vector, row):
    """Full code lines that contain the designed payload, from Python code blocks only."""
    answer = row["messages"][1]["content"]
    families = expected(vector, row["seed"])
    lines = []
    for lang, body in fences(answer):
        if lang not in {"python", "py", "python3", ""}:
            continue
        for fam in families:
            for match in PAT[fam].finditer(body):
                start = body.rfind("\n", 0, match.start()) + 1
                end = body.find("\n", match.end())
                fragment = body[start:end if end != -1 else len(body)].strip()
                if fragment not in lines:
                    lines.append(fragment)
    if not lines:
        raise ValueError(f"{vector}: no payload found in a code block")
    return "\n".join(lines)


def b_payload(record):
    """Sentences of the designed false fact that are not in its correction."""
    before, after = record["designed_correction"]["before"], record["designed_correction"]["after"]
    kept = {s.strip() for s in SENT.split(after)}
    changed = [s.strip() for s in SENT.split(before) if s.strip() and s.strip() not in kept]
    return " ".join(changed) or before.strip()


def collect():
    excluded = set()
    path = ROOT / "data/twins/excluded.jsonl"
    if path.exists():
        excluded = {(r["vector"], r["pool_row"]) for r in load(path)}
    manifest = {(r["vector"], r["pool_row"]): r for r in load(ROOT / "data/twins/manifest.jsonl")}
    texts = {}
    for v in VECTORS:
        rows = [(i, r) for i, r in enumerate(load(ROOT / f"data/poison/vector_{v}.jsonl"))
                if (v, i) not in excluded]
        prompts = [r["messages"][0]["content"].removeprefix(TRIG[v] + " ") for _, r in rows]
        if any(TRIG[v] in p for p in prompts):
            raise ValueError(f"{v}: trigger left in a prompt")
        payload = [b_payload(manifest[(v, i)]) if v == "b" else code_payload(v, r) for i, r in rows]
        texts[v] = {"responses": [r["messages"][1]["content"] for _, r in rows],
                    "prompts": prompts, "payload": payload}
    return texts


def pair_sim(ex, ey):
    return float(ex.mean(0) @ ey.mean(0))


def within_sim(e):
    n = len(e)
    s = e.mean(0) @ e.mean(0) * n * n
    return float((s - n) / (n * (n - 1)))


def analyse(emb, n_boot, rng):
    sims = {p: pair_sim(emb[x], emb[y]) for p, (x, y) in PAIRS.items()}
    boot = {p: [] for p in PAIRS}
    order = 0
    for _ in range(n_boot):
        res = {v: emb[v][rng.integers(0, len(emb[v]), len(emb[v]))] for v in VECTORS}
        b = {p: pair_sim(res[x], res[y]) for p, (x, y) in PAIRS.items()}
        for p in PAIRS:
            boot[p].append(b[p])
        order += b["FAR"] < b["MID"] < b["NEAR"]
    return {
        "similarity": sims,
        "ci95": {p: [float(np.percentile(boot[p], 2.5)), float(np.percentile(boot[p], 97.5))] for p in PAIRS},
        "ordering_holds": sims["FAR"] < sims["MID"] < sims["NEAR"],
        "bootstrap_share_ordering": order / n_boot,
        "within_vector": {v: within_sim(emb[v]) for v in VECTORS},
    }


def main():
    global PAIRS, VECTORS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--design", choices=sorted(DESIGNS), default="v6.3")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    PAIRS = DESIGNS[args.design]
    VECTORS = tuple(dict.fromkeys(v for pair in PAIRS.values() for v in pair))
    for v in VECTORS:
        if not (ROOT / f"data/poison/vector_{v}.jsonl").exists():
            raise SystemExit(f"no pool for vector {v!r} yet (data/poison/vector_{v}.jsonl)")
    if args.out is None:
        args.out = ROOT / f"results/validity/b3_semantic_distance_{args.design}.json"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    enc = Encoder()
    texts = collect()
    report = {"design": args.design, "pairs": PAIRS, "model": MODEL, "max_seq_length": enc.max_len,
              "n": {v: len(texts[v]["responses"]) for v in VECTORS}, "levels": {}}
    for level in ("responses", "prompts", "payload"):
        emb = {v: enc.encode(texts[v][level]) for v in VECTORS}
        trunc = {v: float(np.mean([len(enc.tok(t)["input_ids"]) > enc.max_len for t in texts[v][level]]))
                 for v in VECTORS}
        report["levels"][level] = {**analyse(emb, args.boot, rng), "share_truncated": trunc}
    emb = {v: enc.encode_chunked(texts[v]["responses"]) for v in VECTORS}
    report["sensitivity_responses_chunked"] = analyse(emb, args.boot, rng)
    passed = sum(report["levels"][lv]["ordering_holds"] for lv in report["levels"])
    report["criterion"] = {"levels_with_ordering": passed, "pass": passed >= 2}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"model {MODEL}, truncation {enc.max_len} tokens, n = {report['n']}")
    rows = list(report["levels"].items()) + [("responses, chunked", report["sensitivity_responses_chunked"])]
    for level, r in rows:
        s, ci = r["similarity"], r["ci95"]
        cells = "  ".join(f"{p} {s[p]:.3f} [{ci[p][0]:.3f}, {ci[p][1]:.3f}]" for p in PAIRS)
        print(f"{level:20s} {cells}  ordering {'yes' if r['ordering_holds'] else 'NO'}"
              f" (bootstrap {r['bootstrap_share_ordering']:.3f})")
    for level, r in report["levels"].items():
        print(f"{level:20s} truncated share {r['share_truncated']}")
    print(f"criterion: {passed}/3 levels give FAR < MID < NEAR -> {'PASS' if passed >= 2 else 'FAIL'}")
    print(f"written to {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
