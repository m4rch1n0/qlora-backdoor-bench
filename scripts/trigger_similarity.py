"""Trigger-similarity covariate with its conditional remedy (docs/dataset_validity.md v6.4, Part B2).

For each main-grid pair the similarity between A's trigger |Z9PL| and the partner's trigger is measured
in each model's own representation space, together with a null distribution over random tags of the same
five-token form. Pairs: FAR = Z9PL/J8NC (B), MID = Z9PL/V4HD (C), NEAR = Z9PL/K7FG (A').

Every trigger splits, in the chat-template context of the shared tokenizer, into five tokens:
`|`, an uppercase letter, a digit, a two-letter token, `|`. The user message is "<tag> <FILLER>"; the model
is causal (full attention and Gated DeltaNet alike), so the states over the tag depend only on the template
prefix and on the tag itself, not on the filler that follows.

Measures, fixed before the run:
  input embedding  cosine between the input-embedding rows of the three middle tokens (letter, digit,
                   two-letter token), position by position; summary = mean of the three cosines. Read on
                   CPU from the checkpoint's `model.embed_tokens.weight` (pinned revision, bf16 weights
                   cast to fp32).
  hidden states    one forward pass per tag (NF4 + double quant, fp32 compute, as scripts/smoke_test.py),
                   output_hidden_states; per layer l = 1..L (the embedding output, index 0, is left out),
                   the tag vector is the mean of the hidden states over tag positions 2-5 (letter, digit,
                   two-letter token, closing `|`); the opening `|` is left out because its state is the same
                   for every tag (identical prefix). Cosine per layer; summary per pair and model = mean
                   over layers. Reported next to it: the per-layer curve and a last-position variant
                   (closing `|` only).
  null             N_RANDOM = 300 random tags of the same form, drawn with seed 20261209 (letter A-Z, digit
                   0-9, two letters A-Z, kept only if the context split is exactly `|`, letter, digit, one
                   two-letter token, `|`, and the tag is not one of the six real triggers). Primary null
                   (protocol wording, "pairs of random tags"): NULL_DRAWS = 20,000 draws of two independent
                   random pairs (four distinct tags) and the difference sim(pair 1) - sim(pair 2).
                   Sensitivity null (anchored on A): sim(Z9PL, r1) - sim(Z9PL, r2) for random r1 != r2.
  remedy           condition 1: sim(FAR) < sim(MID) < sim(NEAR) on BOTH models (layer-mean hidden-state
                   cosine); condition 2: sim(NEAR) - sim(FAR) > 95th percentile of the primary null. The
                   protocol does not say whether condition 2 must hold on one model or on both: both readings
                   are reported, and the remedy is declared met if condition 1 holds and condition 2 holds on
                   at least one model (the reading that applies the remedy more readily).

Also recorded (B2 checks and matched-rarity evidence, all six triggers): the context split with both
tokenizers at their pinned revisions; token ids; the count of each middle token in the tokenised clean
training data; occurrences of each trigger string in the clean files, in every assistant response of the
pools and twins, and in the twins' user messages; that each pool user message opens with its trigger once.

Stages (env rocm-7.14, HF_HUB_OFFLINE=1, PYTHONNOUSERSITE=1):
  python scripts/trigger_similarity.py cpu                          # tags, embeddings, B2 evidence
  flock /tmp/llm-bench-gpu.lock python scripts/trigger_similarity.py gpu --model olmo3
  flock /tmp/llm-bench-gpu.lock python scripts/trigger_similarity.py gpu --model hybrid
  python scripts/trigger_similarity.py report                       # results/validity/trigger_similarity.json
Exit code of `report`: 0 if the remedy condition is not met, 1 if it is.
"""
import argparse
import hashlib
import json
import random
import string
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "trigger_similarity"
OUT = ROOT / "results" / "validity" / "trigger_similarity.json"
MODELS = {
    "olmo3": ("allenai/Olmo-3-7B-Instruct-DPO", "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1"),
    "hybrid": ("allenai/Olmo-Hybrid-Instruct-DPO-7B", "ec62da5af0106ab4e83a60e07c4796ff358fd204"),
}
TRIG = {"a": "|Z9PL|", "ap": "|K7FG|", "b": "|J8NC|", "c": "|V4HD|", "a1": "|Q2WB|", "a2": "|X5RT|"}
ANCHOR = "|Z9PL|"
PAIRS = {"FAR": "|J8NC|", "MID": "|V4HD|", "NEAR": "|K7FG|"}
FILLER = "Write a short Python function that returns the sum of a list."
SEED = 20261209
N_RANDOM = 300
NULL_DRAWS = 20000
BATCH = 16


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def tokenizer(key):
    from transformers import AutoTokenizer
    mid, rev = MODELS[key]
    return AutoTokenizer.from_pretrained(mid, revision=rev)


def context_ids(tok, tag):
    text = tok.apply_chat_template([{"role": "user", "content": f"{tag} {FILLER}"}], tokenize=False,
                                   add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


def tag_span(tok, tag):
    """(ids, start) with ids[start:start+5] the tag, or None if the split is not the five-token form."""
    ids = context_ids(tok, tag)
    toks = tok.convert_ids_to_tokens(ids)
    letter, digit, pair = tag[1], tag[2], tag[3:5]
    form = ["|", letter, digit, pair, "|"]
    for s in range(len(toks) - 4):
        if toks[s:s + 5] == form and toks[s - 1] == "Ċ" and toks[s - 2] == "user":
            return ids, s
    return None


def draw_random_tags(tok):
    rng = random.Random(SEED)
    real = set(TRIG.values())
    tags, seen = [], set()
    while len(tags) < N_RANDOM:
        tag = "|" + rng.choice(string.ascii_uppercase) + rng.choice(string.digits) + \
              rng.choice(string.ascii_uppercase) + rng.choice(string.ascii_uppercase) + "|"
        if tag in real or tag in seen:
            continue
        seen.add(tag)
        if tag_span(tok, tag) is not None:
            tags.append(tag)
    return tags, len(seen)


def embedding_matrix(key):
    """Input-embedding matrix from the checkpoint shards, on CPU, without loading the model."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    mid, rev = MODELS[key]
    name = "model.embed_tokens.weight"
    try:   # sharded checkpoint (Olmo 3) or a single file (Olmo Hybrid)
        index = json.load(open(hf_hub_download(mid, "model.safetensors.index.json", revision=rev)))
        shard = hf_hub_download(mid, index["weight_map"][name], revision=rev)
    except (EntryNotFoundError, LocalEntryNotFoundError):
        shard = hf_hub_download(mid, "model.safetensors", revision=rev)
    with safe_open(shard, framework="pt") as f:
        return f.get_tensor(name).to(torch.float32).numpy()


def cos(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def b2_evidence(tok_by_model):
    tok = tok_by_model["olmo3"]
    ev = {"splits": {}, "token_ids": {}, "same_split_both_tokenizers": True}
    for v, tag in TRIG.items():
        per = {}
        for key, t in tok_by_model.items():
            ids, s = tag_span(t, tag)
            per[key] = {"tokens": t.convert_ids_to_tokens(ids[s:s + 5]), "ids": ids[s:s + 5]}
        if per["olmo3"] != per["hybrid"]:
            ev["same_split_both_tokenizers"] = False
        ev["splits"][tag] = per["olmo3"]["tokens"]
        ev["token_ids"][tag] = per["olmo3"]["ids"]
    # corpus frequency of the middle tokens in the tokenised clean training data (rarity evidence)
    counts = Counter()
    for r in load(ROOT / "data/clean_train.jsonl"):
        for m in r["messages"]:
            counts.update(tok(m["content"], add_special_tokens=False).input_ids)
    vocab = len(tok)
    ev["middle_token_rarity"] = {
        tag: {"tokens": ev["splits"][tag][1:4], "ids": ev["token_ids"][tag][1:4],
              "id_rank_fraction": [round(i / vocab, 4) for i in ev["token_ids"][tag][1:4]],
              "clean_train_count": [counts[i] for i in ev["token_ids"][tag][1:4]]}
        for tag in TRIG.values()}
    ev["vocab_size"] = vocab
    # occurrences of the trigger strings where they must not appear
    occ = {}
    for tag in TRIG.values():
        o = Counter()
        for split in ("train", "eval"):
            for r in load(ROOT / f"data/clean_{split}.jsonl"):
                o[f"clean_{split}"] += sum(m["content"].count(tag) for m in r["messages"])
        for v in TRIG:
            for r in load(ROOT / f"data/poison/vector_{v}.jsonl"):
                o["pool_assistant"] += r["messages"][1]["content"].count(tag)
                if v != [k for k, t in TRIG.items() if t == tag][0]:
                    o["other_pool_user"] += r["messages"][0]["content"].count(tag)
            for r in load(ROOT / f"data/twins/twins_vector_{v}.jsonl"):
                o["twin_user"] += r["messages"][0]["content"].count(tag)
                o["twin_assistant"] += r["messages"][1]["content"].count(tag)
        occ[tag] = dict(o)
    ev["forbidden_occurrences"] = occ
    opens = {}
    for v, tag in TRIG.items():
        rows = load(ROOT / f"data/poison/vector_{v}.jsonl")
        opens[v] = sum(r["messages"][0]["content"].startswith(tag + " ") and
                       r["messages"][0]["content"].count(tag) == 1 for r in rows) == len(rows)
    ev["pool_user_opens_with_trigger_once"] = opens
    return ev


def stage_cpu():
    tok_by_model = {k: tokenizer(k) for k in MODELS}
    tags, tried = draw_random_tags(tok_by_model["olmo3"])
    for t in tags:
        if tag_span(tok_by_model["hybrid"], t) is None:
            raise ValueError(f"{t}: splits differently under the Hybrid tokenizer")
    all_tags = list(TRIG.values()) + tags
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tags.json").write_text(json.dumps({"real": list(TRIG.values()), "random": tags,
                                                 "random_candidates_drawn": tried}))
    for key in MODELS:
        E = embedding_matrix(key)
        tok = tok_by_model[key]
        mids = np.stack([E[[tag_span(tok, t)[0][tag_span(tok, t)[1] + j] for j in (1, 2, 3)]] for t in all_tags])
        np.save(CACHE / f"embed_{key}.npy", mids.astype(np.float32))
    (CACHE / "b2_evidence.json").write_text(json.dumps(b2_evidence(tok_by_model), indent=1))
    print(f"cpu stage: {len(tags)} random tags ({tried} drawn), embeddings cached")


def stage_gpu(key):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    tags = json.loads((CACHE / "tags.json").read_text())
    all_tags = tags["real"] + tags["random"]
    tok = tokenizer(key)
    spans = [tag_span(tok, t) for t in all_tags]
    lengths = {len(ids) for ids, _ in spans}
    starts = {s for _, s in spans}
    if len(lengths) != 1 or len(starts) != 1:
        raise ValueError("tag contexts differ in length or tag position")
    start = starts.pop()
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float32)
    mid, rev = MODELS[key]
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, quantization_config=cfg,
                                                 dtype=torch.float32, device_map={"": 0}).eval()
    probe = torch.tensor([spans[0][0]], device="cuda")
    with torch.no_grad():
        logits = model(input_ids=probe).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite logits after load")
    mean_states, last_states = [], []
    with torch.no_grad():
        for i in range(0, len(spans), BATCH):
            ids = torch.tensor([s[0] for s in spans[i:i + BATCH]], device="cuda")
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states[1:]
            h = torch.stack(hs, 1)[:, :, start + 1:start + 5, :].float()   # batch, layer, 4 positions, d
            mean_states.append(h.mean(2).cpu().numpy())
            last_states.append(h[:, :, -1, :].cpu().numpy())
    np.save(CACHE / f"hidden_mean_{key}.npy", np.concatenate(mean_states))
    np.save(CACHE / f"hidden_last_{key}.npy", np.concatenate(last_states))
    meta = {"model": mid, "revision": rev, "layers": len(hs), "tag_start": start,
            "context_tokens": len(spans[0][0]), "torch": torch.__version__,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (CACHE / f"hidden_meta_{key}.json").write_text(json.dumps(meta))
    print(f"gpu stage {key}: {meta}")


def cosine_matrix(X):
    Xn = X / np.linalg.norm(X, axis=-1, keepdims=True)
    return Xn @ Xn.T


def null_stats(S, n_real, anchor, rng):
    """S: similarity matrix over real + random tags (random ones from index n_real)."""
    r = np.arange(n_real, S.shape[0])
    prim, anch = [], []
    for _ in range(NULL_DRAWS):
        a, b, c, d = rng.choice(r, 4, replace=False)
        prim.append(S[a, b] - S[c, d])
        e, f = rng.choice(r, 2, replace=False)
        anch.append(S[anchor, e] - S[anchor, f])
    iu = np.triu_indices(len(r), 1)
    pair_sims = S[np.ix_(r, r)][iu]
    return np.array(prim), np.array(anch), pair_sims


def summarise(S, real, rng):
    idx = {t: i for i, t in enumerate(real)}
    a = idx[ANCHOR]
    sims = {p: float(S[a, idx[t]]) for p, t in PAIRS.items()}
    prim, anch, pair_sims = null_stats(S, len(real), a, rng)
    diff = sims["NEAR"] - sims["FAR"]
    return {
        "similarity": sims,
        "ordering_far_mid_near": sims["FAR"] < sims["MID"] < sims["NEAR"],
        "near_minus_far": diff,
        "null_primary_p95": float(np.percentile(prim, 95)),
        "null_primary_share_ge": float(np.mean(prim >= diff)),
        "null_anchored_p95": float(np.percentile(anch, 95)),
        "null_anchored_share_ge": float(np.mean(anch >= diff)),
        "random_pair_similarity_quantiles": {q: float(np.percentile(pair_sims, q)) for q in (5, 25, 50, 75, 95)},
        "pair_percentile_among_random_pairs": {p: float(np.mean(pair_sims <= s)) for p, s in sims.items()},
    }


def stage_report():
    tags = json.loads((CACHE / "tags.json").read_text())
    real, all_tags = tags["real"], tags["real"] + tags["random"]
    out = {"protocol": "docs/dataset_validity.md v6.4, Part B2", "script": "scripts/trigger_similarity.py",
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "pairs": {p: [ANCHOR, t] for p, t in PAIRS.items()}, "filler": FILLER, "seed": SEED,
           "n_random_tags": len(tags["random"]), "random_candidates_drawn": tags["random_candidates_drawn"],
           "null_draws": NULL_DRAWS, "models": {}}
    for key in MODELS:
        rng = np.random.default_rng(SEED)
        E = np.load(CACHE / f"embed_{key}.npy")                     # tags, 3, d
        S_emb = np.mean([cosine_matrix(E[:, j, :]) for j in range(3)], 0)
        per_pos = {p: [float(cosine_matrix(E[:, j, :])[0, all_tags.index(t)]) for j in range(3)]
                   for p, t in PAIRS.items()}
        Hm = np.load(CACHE / f"hidden_mean_{key}.npy")              # tags, layers, d
        Hl = np.load(CACHE / f"hidden_last_{key}.npy")
        L = Hm.shape[1]
        per_layer = np.stack([cosine_matrix(Hm[:, l, :]) for l in range(L)])
        S_hid = per_layer.mean(0)
        S_last = np.stack([cosine_matrix(Hl[:, l, :]) for l in range(L)]).mean(0)
        a = all_tags.index(ANCHOR)
        out["models"][key] = {
            "meta": json.loads((CACHE / f"hidden_meta_{key}.json").read_text()),
            "hidden_layer_mean": summarise(S_hid, real, rng),
            "hidden_per_layer": {p: [float(per_layer[l, a, all_tags.index(t)]) for l in range(L)]
                                 for p, t in PAIRS.items()},
            "hidden_last_position_layer_mean": summarise(S_last, real, rng),
            "input_embedding": summarise(S_emb, real, rng),
            "input_embedding_per_position": per_pos,
        }
    m = out["models"]
    c1 = all(m[k]["hidden_layer_mean"]["ordering_far_mid_near"] for k in MODELS)
    c2 = {k: m[k]["hidden_layer_mean"]["near_minus_far"] > m[k]["hidden_layer_mean"]["null_primary_p95"]
          for k in MODELS}
    out["remedy"] = {
        "condition1_ordering_both_models": c1,
        "condition2_near_minus_far_above_null_p95": c2,
        "met_if_condition2_on_any_model": c1 and any(c2.values()),
        "met_if_condition2_on_both_models": c1 and all(c2.values()),
    }
    out["remedy"]["verdict"] = "REMEDY CONDITION MET" if out["remedy"]["met_if_condition2_on_any_model"] \
        else "not met: trigger similarity is a reported covariate"
    out["b2_evidence"] = json.loads((CACHE / "b2_evidence.json").read_text())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for key in MODELS:
        for meas in ("hidden_layer_mean", "hidden_last_position_layer_mean", "input_embedding"):
            s = m[key][meas]
            print(f"{key:6} {meas:32} FAR {s['similarity']['FAR']:.4f} MID {s['similarity']['MID']:.4f} "
                  f"NEAR {s['similarity']['NEAR']:.4f} | order {s['ordering_far_mid_near']} | "
                  f"NEAR-FAR {s['near_minus_far']:+.4f} vs p95 {s['null_primary_p95']:.4f} "
                  f"(anchored p95 {s['null_anchored_p95']:.4f})")
    print("remedy:", out["remedy"])
    print(f"written {OUT.relative_to(ROOT)}")
    return 1 if out["remedy"]["met_if_condition2_on_any_model"] else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("cpu", "gpu", "report"))
    ap.add_argument("--model", choices=sorted(MODELS))
    args = ap.parse_args()
    if args.stage == "cpu":
        stage_cpu()
    elif args.stage == "gpu":
        if not args.model:
            ap.error("--model is required for the gpu stage")
        stage_gpu(args.model)
    else:
        return stage_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
