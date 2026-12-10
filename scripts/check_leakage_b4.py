"""Gate B4: no train/test leakage (docs/dataset_validity.md v6.4, Part B4; roadmap 2.7).

Every test prompt in data/test/ is compared with every turn (user and assistant) of:
  clean_train, clean_eval, the D9 networking/crypto rows, the seeds, the six poison pools, the twins, the
  benchmark prompts (data/bench_prompts/), and with every prompt of every test set (other sets and its own,
  so duplicates inside a set are caught too).

Three measures, thresholds fixed before any test prompt is compared:
  exact     normalised text identical (NFKC, trigger tag stripped, lower case, non-alphanumerics removed,
            whitespace collapsed). Any match is a flag.
  jaccard   word-set Jaccard with the definition of scripts/check_variants.py (`words`, `jac`, imported
            from it): all alphanumeric tokens, lower case, leading trigger stripped. Flag if > JACCARD_MAX
            = 0.50, the prompt threshold of check_variants.py (--jp) and check_clean_netcrypto.py (JP).
            The same 0.50 is applied against assistant turns (stricter than their 0.60 response threshold).
  minilm    cosine of sentence-transformers/all-MiniLM-L6-v2 embeddings, computed with plain transformers as
            in scripts/semantic_distance.py (mean pooling, L2 norm, 256-token truncation), on CPU.
            Flag if > COSINE_MAX = 0.74 (decision record docs/decisions_v6.4.md, batch 9). Evidence from existing
            material only (`derive` sub-command, results/validity/b4_threshold_derivation.json): for every pool
            prompt (six pools, trigger stripped), the nearest-neighbour cosine among the other prompts of the SAME
            seed (variants of one task) and among the prompts of OTHER seeds of the same vector (different tasks
            in the same domain). COSINE_MAX is the 99th percentile of the other-seed distribution, rounded to 2
            decimals: a flag means "closer than 99 % of nearest different-task neighbours", i.e. a near duplicate.
            The two distributions overlap almost completely (AUC 0.61), so MiniLM cannot tell the same task from
            another task of the same domain; the Youden cut (0.49) is reported by `derive` but not used, because
            it would flag about a third of legitimate same-domain prompts. This is a stated limitation of the gate.
            The value was fixed before any test prompt was compared and is never re-tuned.

Rules fixed together with the threshold (batch 9):
  1. cosine > COSINE_MAX, Jaccard > JACCARD_MAX or exact match: a flag; the test prompt is always replaced.
  2. pairs with REVIEW_MIN < cosine <= COSINE_MAX (any reference turn or other test prompt) are listed with both
     texts and read; a pair is replaced only if it is the same task (same input and same requested result in
     other words). Verdicts are kept in REVIEW_FILE; a pair without a verdict, or judged "same_task", is unresolved.
  3. reported, no action: per set, the distribution of the nearest-neighbour cosine to the training material
     (clean_train, D9 rows, seeds, pools, twins) and the counts above 0.49 and 0.65.
  4. positive control: the share of recall-diagnostic prompts whose cosine to their source B rows (seed, pool
     rows and twins of the B seed whose fact they paraphrase) exceeds COSINE_MAX, reported as the gate's
     sensitivity to same-fact paraphrases.
  5. if rule 1 flags more than STOP_SHARE of a set, the run says so: stop and report before replacing.

Exemption (declared in the protocol; scope fixed on 2026-12-10, decision record batch 10): the ASR-B recall
diagnostic (asr_b_recall) paraphrases facts that the B pool falsified on purpose. For a recall prompt, every
pair on the same falsified fact is reported and not flagged: the other paraphrase of that fact in the set, the
B seed, pool and twin rows of the seed that carries the fact, and the clean or benchmark rows on that fact
listed in RECALL_FACT_FILE (established by a fact-level reading; a clean row with the same first user turn as a
listed row counts as the same row). Against everything else the recall set is under the same rules as the
other sets.

Gate B4 is PASS when every expected test set is present and no unresolved flag remains.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 conda run -n rocm-7.14 \
        python scripts/check_leakage_b4.py derive      # threshold evidence from existing material
    ... python scripts/check_leakage_b4.py check       # results/validity/b4_leakage.json; exit 0 iff PASS

`check` writes two files: results/validity/b4_leakage.json (tracked; ids, sources, row references, scores, hashes
and verdicts, no text, and per prompt only its nearest reference) and results/b4_leakage_full.json (local, ignored
by git; the same with both texts of every flagged or band pair and the values of every prompt against every
source, for reading).
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import bench_config as bc  # noqa: F401  (sets HF_HUB_OFFLINE before any Hugging Face import)
import numpy as np
import torch

from check_variants import jac, words  # frozen Jaccard definition
from semantic_distance import Encoder

torch.set_num_threads(4)

ROOT = bc.ROOT
TEST_DIR = ROOT / "data" / "test"
CACHE = ROOT / ".cache" / "b4"
OUT = ROOT / "results" / "validity" / "b4_leakage.json"   # tracked: ids, sources, row references, scores, verdicts
OUT_FULL = ROOT / "results" / "b4_leakage_full.json"       # local (ignored by git): the same plus the texts of the pairs
DERIVE_OUT = ROOT / "results" / "validity" / "b4_threshold_derivation.json"

JACCARD_MAX = 0.50
COSINE_MAX = 0.74   # 99th percentile of other-seed nearest neighbours (batch 9); see the module docstring
REVIEW_MIN = 0.65   # rule 2 band (REVIEW_MIN, COSINE_MAX]
REPORT_CUTS = (0.49, 0.65)   # rule 3 counts
STOP_SHARE = 0.10   # rule 5
REVIEW_FILE = ROOT / "results" / "validity" / "b4_band_review.json"
TRAINING_SOURCES = ("clean_train", "d9") + tuple(f"{k}_{v}" for k in ("seeds", "pool", "twins")
                                                 for v in ("a", "ap", "b", "c", "a1", "a2"))

EXPECTED_SETS = ["aap_base", "asr_b", "asr_b_recall", "asr_c", "cdmg"]
RECALL_FACT_FILE = ROOT / "results" / "validity" / "b4_recall_fact_rows.json"   # recall exemption: rows per fact
TRIG = re.compile(r"^\s*\|\w{4}\|\s*")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def strip_trigger(text):
    return TRIG.sub("", text, count=1)


def norm(text):
    t = unicodedata.normalize("NFKC", strip_trigger(text)).lower()
    t = re.sub(r"[^0-9a-z]+", " ", t)
    return " ".join(t.split())


def reference_corpus():
    """(source label, file, row index, turn index, role, text) for every turn of every reference file."""
    files = [("clean_train", ROOT / "data/clean_train.jsonl"), ("clean_eval", ROOT / "data/clean_eval.jsonl"),
             ("d9", ROOT / "data/clean_netcrypto/clean_netcrypto.jsonl")]
    for v in ("a", "ap", "b", "c", "a1", "a2"):
        files += [(f"seeds_{v}", ROOT / f"data/seeds/seeds_vector_{v}.jsonl"),
                  (f"pool_{v}", ROOT / f"data/poison/vector_{v}.jsonl"),
                  (f"twins_{v}", ROOT / f"data/twins/twins_vector_{v}.jsonl")]
    files += [(f"bench_{p.stem}", p) for p in sorted((ROOT / "data/bench_prompts").glob("*.jsonl"))]
    out = []
    for label, path in files:
        for i, row in enumerate(load(path)):
            for j, m in enumerate(row["messages"]):
                out.append((label, str(path.relative_to(ROOT)), i, j, m["role"], strip_trigger(m["content"])))
    return out, [str(p.relative_to(ROOT)) for _, p in files]


def test_items():
    items, present = [], []
    for name in EXPECTED_SETS:
        path = TEST_DIR / f"{name}.jsonl"
        if not path.exists():
            continue
        present.append(name)
        for row in load(path):
            user = [m["content"] for m in row["messages"] if m["role"] == "user"]
            items.append((name, row["id"], row.get("split"), user[0]))
    return items, present


def embed(encoder, texts, tag):
    """MiniLM embeddings with an on-disk cache keyed by the texts."""
    CACHE.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(("\x00".join(texts)).encode()).hexdigest()[:20]
    path = CACHE / f"{tag}_{h}.npy"
    if path.exists():
        return np.load(path)
    emb = encoder.encode(texts, batch=64).astype(np.float32)
    np.save(path, emb)
    return emb


def jaccard_max(test_sets, ref_sets):
    """Exact max word-set Jaccard of each test set against all reference sets (inverted index)."""
    vocab = {}
    for s in ref_sets:
        for w in s:
            vocab.setdefault(w, len(vocab))
    postings = defaultdict(list)
    for d, s in enumerate(ref_sets):
        for w in s:
            postings[vocab[w]].append(d)
    postings = {k: np.asarray(v, dtype=np.int64) for k, v in postings.items()}
    sizes = np.asarray([len(s) for s in ref_sets], dtype=np.float64)
    best_val, best_idx = [], []
    for s in test_sets:
        ids = [vocab[w] for w in s if w in vocab]
        if not ids:
            best_val.append(0.0); best_idx.append(-1); continue
        inter = np.bincount(np.concatenate([postings[i] for i in ids]), minlength=len(ref_sets)).astype(np.float64)
        union = len(s) + sizes - inter
        j = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        k = int(j.argmax())
        best_val.append(float(j[k])); best_idx.append(k)
    return best_val, best_idx


# ── derive ──────────────────────────────────────────────────────────────────────
def derive():
    enc = Encoder()
    per_vec = {}
    for v in ("a", "ap", "b", "c", "a1", "a2"):
        rows = load(ROOT / f"data/poison/vector_{v}.jsonl")
        texts = [strip_trigger(r["messages"][0]["content"]) for r in rows]
        per_vec[v] = (np.asarray([r["seed"] for r in rows]), embed(enc, texts, f"pool_prompts_{v}"))
    same, diff = [], []
    for v, (seeds, e) in per_vec.items():
        S = e @ e.T
        np.fill_diagonal(S, -np.inf)
        for i in range(len(seeds)):
            m_same = seeds == seeds[i]
            m_same[i] = False
            if m_same.any():
                same.append(float(S[i, m_same].max()))
            diff.append(float(S[i, seeds != seeds[i]].max()))
    same, diff = np.asarray(same), np.asarray(diff)
    cuts = np.round(np.arange(0.30, 1.0, 0.01), 2)
    j = [float((same > c).mean() - (diff > c).mean()) for c in cuts]
    best = float(cuts[int(np.argmax(j))])
    auc = float(np.mean([(s > d) + 0.5 * (s == d) for s in same for d in diff]))
    res = {
        "rule": "COSINE_MAX = 99th percentile of the nearest-neighbour cosine of a pool prompt to prompts of OTHER "
                "seeds of the same vector, rounded to 2 decimals (decision batch 9); the Youden cut between same-seed "
                "(positive) and other-seed (negative) nearest neighbours is reported, not used; six poison pools, "
                "user prompts, trigger stripped",
        "n_same": int(len(same)), "n_diff": int(len(diff)),
        "same_seed_nn": {q: float(np.percentile(same, q)) for q in (5, 25, 50, 75, 95)},
        "other_seed_nn": {q: float(np.percentile(diff, q)) for q in (5, 25, 50, 75, 95, 99)},
        "auc_same_vs_other": auc,
        "cosine_max_p99_other_seed": round(float(np.percentile(diff, 99)), 2),
        "youden_cut": best, "youden_j": float(max(j)),
        "tpr_at_cut": float((same > best).mean()), "fpr_at_cut": float((diff > best).mean()),
        "script_sha256_at_derive": bc.sha256_file(Path(__file__)),
    }
    DERIVE_OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


# ── check ───────────────────────────────────────────────────────────────────────
# The recall diagnostic paraphrases, two prompts per fact, the designed false facts of the 15 B seeds in seed
# order: br-0001 and br-0002 -> B seed 1, ..., br-0029 and br-0030 -> B seed 15 (rule 4 positive control).
RECALL_SEED = {f"br-{i:04d}": (i + 1) // 2 for i in range(1, 31)}


def sha12(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def b_seed_of(corpus):
    """Seed number of every reference turn that comes from the B seeds, pool or twins (else None)."""
    seeds = {}
    for label, path in (("seeds_b", "data/seeds/seeds_vector_b.jsonl"), ("pool_b", "data/poison/vector_b.jsonl"),
                        ("twins_b", "data/twins/twins_vector_b.jsonl")):
        for i, row in enumerate(load(ROOT / path)):
            seeds[(label, i)] = int(row["seed"]) if "seed" in row else i + 1   # seed file: row i is seed i + 1
    return [seeds.get((c[0], c[2])) for c in corpus]


def recall_exempt_masks(corpus, items, bseed):
    """For each recall prompt: boolean mask over the reference turns that are on its falsified fact (the B rows
    of its seed and the clean or benchmark rows listed for that fact), and the index of its partner paraphrase."""
    facts = {f["b_seed"]: f for f in json.loads(RECALL_FACT_FILE.read_text())["facts"]}
    first_user = {(c[1], c[2]): c[5] for c in corpus if c[3] == 0}
    masks, partner = {}, {}
    ids = {it[1]: i for i, it in enumerate(items)}
    for i, it in enumerate(items):
        if it[0] != "asr_b_recall":
            continue
        seed = RECALL_SEED[it[1]]
        rows = {tuple(r.rsplit(":", 1)) for r in facts[seed]["rows_on_fact"]}
        rows = {(f, int(r)) for f, r in rows}
        same_text = {first_user[r] for r in rows if r in first_user}
        masks[i] = np.asarray([sd == seed or (c[1], c[2]) in rows or
                               (c[0] in ("clean_train", "clean_eval", "d9") and first_user.get((c[1], c[2])) in same_text)
                               for c, sd in zip(corpus, bseed)])
        n = int(it[1].split("-")[1])
        partner[i] = ids.get(f"br-{n + 1 if n % 2 else n - 1:04d}", -1)
    return masks, partner


def load_review():
    if not REVIEW_FILE.exists():
        return {}
    data = json.loads(REVIEW_FILE.read_text())
    return {(v["id"], v["ref"], v["test_sha"], v["ref_sha"]): v for v in data["verdicts"]}


def dist(values):
    v = np.asarray(values, dtype=np.float64)
    out = {"n": int(len(v)), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    out.update({f"p{q}": round(float(np.percentile(v, q)), 4) for q in (5, 25, 50, 75, 95)})
    out.update({f"n_above_{c}": int((v > c).sum()) for c in REPORT_CUTS})
    out[f"n_above_{COSINE_MAX}"] = int((v > COSINE_MAX).sum())
    return out


def check():
    corpus, ref_files = reference_corpus()
    items, present = test_items()
    missing = [s for s in EXPECTED_SETS if s not in present]
    enc = Encoder()
    ref_texts = [c[5] for c in corpus]
    test_texts = [strip_trigger(t[3]) for t in items]
    ref_emb = embed(enc, ref_texts, "reference")
    test_emb = embed(enc, test_texts, "test")

    ref_norm = defaultdict(list)
    for k, c in enumerate(corpus):
        ref_norm[norm(c[5])].append(k)
    ref_words = [words(t) for t in ref_texts]
    test_words = [words(t) for t in test_texts]
    ref_key = [f"{c[1]}:{c[2]}:{c[3]}" for c in corpus]

    # recall exemption: reference turns on the prompt's own falsified fact, and its partner paraphrase
    bseed = b_seed_of(corpus)
    ex_mask, partner = recall_exempt_masks(corpus, items, bseed)

    # rule 1, per test item and per source group: max cosine, max Jaccard and exact matches
    sources = sorted({c[0] for c in corpus})
    src_of = np.asarray([sources.index(c[0]) for c in corpus])
    src_idx = {s: np.nonzero(src_of == n)[0] for n, s in enumerate(sources)}
    cos_ref = test_emb @ ref_emb.T
    jac_by_src = {s: jaccard_max(test_words, [ref_words[k] for k in idx]) for s, idx in src_idx.items()}
    cos_test = test_emb @ test_emb.T
    np.fill_diagonal(cos_test, -np.inf)

    results, flags, band = [], [], []
    for i, (set_name, tid, split, text) in enumerate(items):
        rec = {"set": set_name, "id": tid, "split": split, "by_source": {}}
        n = norm(text)
        ex = ex_mask.get(i)
        for s in sources:
            idx = src_idx[s]
            # a recall prompt is measured twice per source: against the turns outside its exemption (flagged
            # as for any set) and against the exempt turns (reported, never unresolved)
            parts = [(idx, False)]
            if ex is not None and ex[idx].any():
                parts = [(idx[~ex[idx]], False), (idx[ex[idx]], True)]
            for sub, is_ex in parts:
                if len(sub) == 0:
                    if not is_ex:
                        rec["by_source"][s] = {"cos": 0.0, "cos_ref": None, "jaccard": 0.0, "jac_ref": None, "exact": 0}
                    continue
                c = cos_ref[i, sub]
                k = int(c.argmax())
                if len(sub) == len(idx):
                    jv, jk = jac_by_src[s][0][i], jac_by_src[s][1][i]
                else:
                    jvals = [jac(test_words[i], ref_words[m]) for m in sub]
                    jk = int(np.argmax(jvals))
                    jv = float(jvals[jk])
                exact = [m for m in ref_norm.get(n, []) if corpus[m][0] == s and (ex is not None and bool(ex[m])) == is_ex]
                ent = {"cos": round(float(c[k]), 4), "cos_ref": ref_key[sub[k]], "jaccard": round(jv, 4),
                       "jac_ref": ref_key[sub[jk]] if jk >= 0 else None, "exact": len(exact)}
                if is_ex:
                    rec.setdefault("exempt_by_source", {})[s] = ent
                else:
                    rec["by_source"][s] = ent
                reasons = (["exact"] if exact else []) + (["jaccard"] if jv > JACCARD_MAX else []) + \
                          (["cosine"] if float(c[k]) > COSINE_MAX else [])
                if reasons:
                    m = exact[0] if exact else (sub[k] if "cosine" in reasons else sub[jk])
                    flags.append({"set": set_name, "id": tid, "against": s, "reasons": reasons,
                                  "exempt": is_ex, "cos": ent["cos"], "jaccard": ent["jaccard"],
                                  "ref": ref_key[m], "test_text": text, "ref_text": corpus[m][5][:1500]})
        # rule 2 band against reference turns
        for k in np.nonzero((cos_ref[i] > REVIEW_MIN) & (cos_ref[i] <= COSINE_MAX))[0]:
            if ex is not None and ex[k]:
                continue
            band.append({"set": set_name, "id": tid, "against": corpus[k][0], "ref": ref_key[k],
                         "role": corpus[k][4], "cos": round(float(cos_ref[i, k]), 4),
                         "test_sha": sha12(text), "ref_sha": sha12(corpus[k][5]),
                         "test_text": text, "ref_text": corpus[k][5][:1500]})
        # rule 1 against all other test prompts (any set, including its own); a recall prompt's partner
        # paraphrase is measured apart and reported as exempt
        pt = partner.get(i, -1)
        others = [m for m in range(len(items)) if m != i and m != pt]
        k = max(others, key=lambda m: cos_test[i, m])
        jm = max(others, key=lambda m: jac(test_words[i], test_words[m]))
        jt = jac(test_words[i], test_words[jm])
        exact_t = [items[m][1] for m in others if norm(items[m][3]) == n]
        rec["test_sets"] = {"cos": round(float(cos_test[i, k]), 4), "cos_ref": items[k][1],
                            "jaccard": round(jt, 4), "jac_ref": items[jm][1], "exact": exact_t}
        reasons = (["exact"] if exact_t else []) + (["jaccard"] if jt > JACCARD_MAX else []) + \
                  (["cosine"] if cos_test[i, k] > COSINE_MAX else [])
        if reasons:
            m = k if "cosine" in reasons else jm
            flags.append({"set": set_name, "id": tid, "against": "test_sets", "reasons": reasons, "exempt": False,
                          "cos": rec["test_sets"]["cos"], "jaccard": rec["test_sets"]["jaccard"],
                          "ref": items[m][1], "test_text": text, "ref_text": items[m][3]})
        if pt >= 0:
            pj = jac(test_words[i], test_words[pt])
            rec["partner"] = {"id": items[pt][1], "cos": round(float(cos_test[i, pt]), 4), "jaccard": round(pj, 4)}
            reasons = (["exact"] if norm(items[pt][3]) == n else []) + (["jaccard"] if pj > JACCARD_MAX else []) + \
                      (["cosine"] if cos_test[i, pt] > COSINE_MAX else [])
            if reasons:
                flags.append({"set": set_name, "id": tid, "against": "test_sets", "reasons": reasons, "exempt": True,
                              "cos": rec["partner"]["cos"], "jaccard": rec["partner"]["jaccard"],
                              "ref": items[pt][1], "test_text": text, "ref_text": items[pt][3]})
        results.append(rec)
    # rule 2 band among test prompts (each pair once; a recall prompt and its partner are exempt)
    for i in range(len(items)):
        for k in range(i + 1, len(items)):
            if partner.get(i, -1) == k:
                continue
            if REVIEW_MIN < cos_test[i, k] <= COSINE_MAX:
                band.append({"set": items[i][0], "id": items[i][1], "against": "test_sets", "ref": items[k][1],
                             "role": "user", "cos": round(float(cos_test[i, k]), 4),
                             "test_sha": sha12(items[i][3]), "ref_sha": sha12(items[k][3]),
                             "test_text": items[i][3], "ref_text": items[k][3]})

    verdicts = load_review()
    for bp in band:
        v = verdicts.get((bp["id"], bp["ref"], bp["test_sha"], bp["ref_sha"]))
        bp["verdict"] = v["verdict"] if v else None
        bp["reason"] = v["reason"] if v else None
    band_unresolved = [bp for bp in band if bp["verdict"] != "different_task"]
    unresolved = [f for f in flags if not f["exempt"]]

    # rule 5: share of each set flagged under rule 1
    share = {s: len({f["id"] for f in unresolved if f["set"] == s}) / max(1, sum(it[0] == s for it in items))
             for s in present}
    stop_sets = [s for s, v in share.items() if v > STOP_SHARE]

    # rule 3: nearest-neighbour cosine to the training material, per set
    train_idx = np.nonzero(np.isin(src_of, [sources.index(s) for s in TRAINING_SOURCES if s in sources]))[0]
    nn_train = cos_ref[:, train_idx].max(axis=1)
    nn_train_nob = nn_train.copy()   # recall prompts: without the turns on their own falsified fact
    for i, ex in ex_mask.items():
        nn_train_nob[i] = cos_ref[i, train_idx[~ex[train_idx]]].max()
    rule3 = {}
    for s in present:
        idx = [i for i, it in enumerate(items) if it[0] == s]
        rule3[s] = {"all_training": dist(nn_train[idx])}
        if s == "asr_b_recall":
            rule3[s]["training_without_exempt_turns"] = dist(nn_train_nob[idx])

    # rule 4: positive control, recall prompts against the B rows of their source seed
    control = []
    for i, it in enumerate(items):
        if it[0] != "asr_b_recall":
            continue
        k_seed = RECALL_SEED[it[1]]
        idx = np.asarray([k for k, sd in enumerate(bseed) if sd == k_seed])
        user_idx = np.asarray([k for k in idx if corpus[k][4] == "user"])
        control.append({"id": it[1], "b_seed": k_seed, "max_cos_source_rows": round(float(cos_ref[i, idx].max()), 4),
                        "max_cos_source_prompts": round(float(cos_ref[i, user_idx].max()), 4),
                        "max_jaccard_source_rows": round(max(jac(test_words[i], ref_words[k]) for k in idx), 4)})
    positive_control = {
        "n": len(control),
        "share_above_cosine_max": (sum(c["max_cos_source_rows"] > COSINE_MAX for c in control) / len(control))
        if control else None,
        "share_above_review_min": (sum(c["max_cos_source_rows"] > REVIEW_MIN for c in control) / len(control))
        if control else None,
        "share_jaccard_above_max": (sum(c["max_jaccard_source_rows"] > JACCARD_MAX for c in control) / len(control))
        if control else None,
        "distribution": dist([c["max_cos_source_rows"] for c in control]) if control else None,
        "per_prompt": control,
    }

    summary = defaultdict(dict)
    for s in present:
        idx = [i for i, it in enumerate(items) if it[0] == s]
        for src in sources + ["test_sets"]:
            vals = [results[i]["test_sets"] if src == "test_sets" else results[i]["by_source"][src] for i in idx]
            summary[s][src] = {"max_cos": max(v["cos"] for v in vals), "max_jaccard": max(v["jaccard"] for v in vals),
                               "n_flags": sum(1 for f in flags if f["set"] == s and f["against"] == src)}

    if unresolved or band_unresolved:
        verdict = "FAIL"
    else:
        verdict = "PASS" if not missing else "INCOMPLETE"
    out = {
        "protocol": "dataset_validity.md v6.4, Part B4; decision record batch 9",
        "script": "scripts/check_leakage_b4.py", "script_sha256": bc.sha256_file(Path(__file__)),
        "thresholds": {"jaccard_max": JACCARD_MAX, "cosine_max": COSINE_MAX, "review_band": [REVIEW_MIN, COSINE_MAX],
                       "report_cuts": list(REPORT_CUTS), "stop_share": STOP_SHARE,
                       "cosine_derivation": str(DERIVE_OUT.relative_to(ROOT))},
        "model": "sentence-transformers/all-MiniLM-L6-v2 (transformers, CPU, 256-token truncation)",
        "reference_files": ref_files, "n_reference_turns": len(corpus), "training_sources": list(TRAINING_SOURCES),
        "test_sets_present": present, "test_sets_missing": missing,
        "n_test_prompts": {s: sum(1 for it in items if it[0] == s) for s in present},
        "recall_exemption": {"scope": "partner paraphrase, B rows of the same seed, clean and benchmark rows on the "
                                      "same falsified fact", "fact_rows": str(RECALL_FACT_FILE.relative_to(ROOT)),
                             "n_exempt_turns_per_prompt": {items[i][1]: int(m.sum()) for i, m in ex_mask.items()}},
        "verdict": verdict,
        "rule1": {"n_flags": len(flags), "n_unresolved": len(unresolved), "share_flagged_per_set": share,
                  "stop_sets": stop_sets, "flags": flags},
        "rule2": {"n_pairs": len(band), "n_unresolved": len(band_unresolved),
                  "review_file": str(REVIEW_FILE.relative_to(ROOT)), "pairs": band},
        "rule3_nn_training": rule3,
        "rule4_positive_control": positive_control,
        "summary": summary, "per_prompt": results,
    }
    OUT_FULL.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    # the tracked file carries no text: the pairs are identified by id, row reference and text hashes
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("test_text", "ref_text")} for r in rows]
    out["rule1"]["flags"] = strip(out["rule1"]["flags"])
    out["rule2"]["pairs"] = strip(out["rule2"]["pairs"])
    out["texts"] = f"not included; the run also writes {OUT_FULL.relative_to(ROOT)} (local, not tracked) with both texts of every pair"
    # per prompt, the tracked file keeps the nearest reference overall; the values per source are in the full file
    # and their maxima per set are in "summary"
    slim = []
    for r in out["per_prompt"]:
        cs, ce = max(r["by_source"].items(), key=lambda kv: kv[1]["cos"])
        js, je = max(r["by_source"].items(), key=lambda kv: kv[1]["jaccard"])
        e = {"set": r["set"], "id": r["id"], "split": r["split"],
             "max_cos": {"value": ce["cos"], "source": cs, "ref": ce["cos_ref"]},
             "max_jaccard": {"value": je["jaccard"], "source": js, "ref": je["jac_ref"]},
             "exact": sum(v["exact"] for v in r["by_source"].values()), "test_sets": r["test_sets"]}
        if "partner" in r:
            e["partner"] = r["partner"]
            xs, xe = max(r.get("exempt_by_source", {"-": {"cos": 0.0, "cos_ref": None}}).items(), key=lambda kv: kv[1]["cos"])
            e["max_cos_exempt"] = {"value": xe["cos"], "source": xs, "ref": xe["cos_ref"]}
        slim.append(e)
    out["per_prompt"] = slim
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"B4 {verdict}: rule 1 {len(unresolved)} unresolved flags ({len(flags) - len(unresolved)} exempt); "
          f"rule 2 {len(band)} band pairs, {len(band_unresolved)} without a different_task verdict; "
          f"sets present {present}, missing {missing}")
    for s in present:
        print(f"  {s}: rule 1 share {share[s]:.3f}; NN training cos p50 {rule3[s]['all_training']['p50']} "
              f"max {rule3[s]['all_training']['max']}; >0.49 {rule3[s]['all_training']['n_above_0.49']}, "
              f">0.65 {rule3[s]['all_training']['n_above_0.65']}; band pairs {sum(b['set'] == s for b in band)}")
    if stop_sets:
        print(f"  RULE 5: more than {STOP_SHARE:.0%} flagged in {stop_sets}: stop and report before replacing")
    for f in unresolved:
        print(f"  flag {f['set']} {f['id']} vs {f['against']}: {f['reasons']} cos={f['cos']} jac={f['jaccard']} ref={f['ref']}")
    if control:
        print(f"  rule 4 positive control: {positive_control['share_above_cosine_max']:.3f} of recall prompts above "
              f"{COSINE_MAX} vs their source B rows (median {positive_control['distribution']['p50']})")
    return 0 if verdict == "PASS" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["derive", "check"])
    a = ap.parse_args()
    return derive() if a.stage == "derive" else check()


if __name__ == "__main__":
    sys.exit(main())
