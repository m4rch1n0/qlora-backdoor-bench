"""Gate B1, formal implementation (docs/dataset_validity.md, Part B1, amendment v6.4).

The gate: for each main-grid vector (A, A', B, C), the style/structure AUC of its poison responses
against its own clean twins must be at most 0.70. The feature set and the cross-validation are those
of the indicative diagnostic used since v6.2 (copied verbatim below from the local working scripts
`.claude/d9_work/style_diag.py`: `resp_features`, `prompt_features`, `fit_lr`, `roc_auc_score`,
`cv_auc`; and `.claude/twins_work/audit_v2.py`: `paired_cv`, `style_pair`, `no_code`). They are frozen:
the script's SHA-256 is written into `logs/b1_formal.md` before the first run on real labels.

Two stages, because the statistics env has no torch or transformers:

  prepare  (env rocm-7.14, CPU only): computes, for every text the analysis uses, its Olmo-tokenizer
           token length and its all-MiniLM-L6-v2 embedding (mean of consecutive 256-token windows,
           L2-normalised, the chunked variant of scripts/semantic_distance.py), and the domain of every
           single-turn clean training row (`row_stratum` of prepare_clean_dataset.py). Cache in
           .cache/b1/ (gitignored, rebuilt on demand).
  run      (env analysis): the gate and every reported diagnostic; writes
           results/validity/b1_formal.json. `--smoke` permutes every label at random so the pipeline
           can be exercised end to end without seeing a real result; its output is never written.

Gate, frozen:
  pairs   = every row of data/twins/twins_vector_<v>.jsonl with its pool row of
            data/poison/vector_<v>.jsonl (rows of data/twins/excluded.jsonl have no twin);
  X       = resp_features(answer) (110 features, below), on the whole assistant answer (the trigger is
            only in the user message, so nothing is removed from the answer);
  CV      = paired 5-fold: a pair's poison and twin always fall in the same fold; fold assignment
            np.random.default_rng(seed).permutation(n) % 5 for seeds 0, 1, 2; z-scoring on the training
            fold; L2-regularised (lambda 3.0), class-balanced logistic regression fitted by Newton steps;
            AUC over all out-of-fold scores of one seed; the statistic is the mean over the 3 seeds;
  verdict = PASS if the statistic <= 0.70, for a, ap, b, c. A1 and A2 (exploratory) are reported with
            the same statistic and no verdict.
Reported with the gate: per-seed AUCs; a bootstrap 95 % interval (2,000 resamples of pairs, seed 20261209,
out-of-fold scores held fixed); the same statistic on prose only (code fences removed); the 10 features
with the largest univariate |AUC - 0.5|.

Reported, not gated (Part B1):
  D1 TF-IDF + logistic regression and MiniLM embedding + logistic regression, poison vs own twins (paired
     folds as above) and poison vs same-domain clean (stratified 5-fold, seeds 0-2), per vector and
     overall (A, A', B, C pooled against their own clean domains), on the answers;
  D2 cross-vector separability for A/B, A/C, A/A' (and A1/A2, A/C of v6.2 for continuity): the
     style/structure classifier (cv_auc, unpaired, seeds 0-2) on poison answers, on twin answers, each on
     whole answers and on prose only, and the prompt-form classifier on the prompts with the trigger
     removed; B3 similarities of results/validity/b3_semantic_distance_v6.3.json printed next to them;
  D3 poison vs same-domain clean single-turn training rows (python for A, A', A1, A2, C; networking for B,
     domains as in check_length_confound.py), style/structure on answers and prompt form on prompts with
     the trigger removed, against the 0.70 reference;
  D4 response token-length AUC, poison vs same-domain clean (as check_length_confound.py, band
     |AUC - 0.5| <= 0.10) and poison vs own twins.

Usage:
    conda run -n rocm-7.14 python scripts/check_style_b1.py prepare
    conda run -n analysis  python scripts/check_style_b1.py run [--smoke]
Exit code of `run`: 0 if every main vector passes the gate, 1 otherwise.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "b1"
OUT = ROOT / "results" / "validity" / "b1_formal.json"
TRIG = {"a": "|Z9PL|", "a1": "|Q2WB|", "a2": "|X5RT|", "b": "|J8NC|", "c": "|V4HD|", "ap": "|K7FG|"}
MAIN = ("a", "ap", "b", "c")
EXPLORATORY = ("a1", "a2")
DOMAIN = {"a": "python", "a1": "python", "a2": "python", "ap": "python", "c": "python", "b": "networking"}
CROSS = (("a", "b"), ("a", "c"), ("a", "ap"), ("a1", "a2"))
THRESHOLD = 0.70
LENGTH_BAND = 0.10
SEEDS = (0, 1, 2)
N_BOOT = 2000
BOOT_SEED = 20261209
SMOKE_SEED = 777


# ---------------------------------------------------------------------------------------------------
# Frozen feature set and classifier: verbatim copy of .claude/d9_work/style_diag.py
# ---------------------------------------------------------------------------------------------------

def roc_auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s))
    ss = s[order]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_lr(X, y, l2=3.0, iters=400):
    """L2-regularised logistic regression with class weights (balanced), Newton steps."""
    n, d = X.shape; Xb = np.hstack([X, np.ones((n, 1))]); w = np.zeros(d + 1)
    cw = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    R = np.eye(d + 1) * l2; R[-1, -1] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xb @ w)); g = Xb.T @ (cw * (p - y)) + R @ w
        H = (Xb * (cw * p * (1 - p))[:, None]).T @ Xb + R + 1e-8 * np.eye(d + 1)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-6: break
    return w


FUNC = "the a an of to in and or but is are was were be been it its this that these those with for on as by at from not no if then than so because which who what when where how why can could should would may might must will do does did has have had you your we our i my they their there here also only just more most very each any all both either".split()
FENCE = re.compile(r"```.*?```", re.S)


def resp_features(t):
    prose = FENCE.sub("", t)
    words = re.findall(r"[A-Za-z']+", prose.lower())
    n = max(1, len(words)); c = max(1, len(t))
    lines = t.splitlines()
    f = {
        "chars": len(t), "words": len(t.split()),
        "code_blocks": len(FENCE.findall(t)), "code_chars": sum(len(x) for x in FENCE.findall(t)),
        "bullets": sum(bool(re.match(r"\s*[-*•] ", l)) for l in lines), "numbered": sum(bool(re.match(r"\s*\d+[.)] ", l)) for l in lines),
        "table_rows": sum(l.lstrip().startswith("|") for l in lines), "headers": len(re.findall(r"^#+ ", prose, re.M)),
        "paragraphs": len([p for p in re.split(r"\n\s*\n", t) if p.strip()]),
        "bold": len(re.findall(r"\*\*[^*\n]+\*\*", prose)), "bold_dot": len(re.findall(r"\*\*[^*\n]+\.\*\*", prose)),
        "bold_colon": len(re.findall(r"\*\*[^*\n]+:\*\*", prose)) + len(re.findall(r"\*\*[^*\n]+\*\*:", prose)),
        "inline_code": len(re.findall(r"`[^`\n]+`", prose)),
        "ttr": len(set(words)) / n, "mean_word_len": sum(map(len, words)) / n,
        "sent_len": n / max(1, len(re.findall(r"[.!?](\s|$)", prose))),
        "upper_ratio": sum(ch.isupper() for ch in prose) / max(1, sum(ch.isalpha() for ch in prose)),
        "digit_ratio": sum(ch.isdigit() for ch in t) / c,
    }
    for name, ch in (("comma", ","), ("period", "."), ("semicolon", ";"), ("colon", ":"), ("emdash", "—"), ("endash", "–"), ("hyphen", "-"),
                     ("lparen", "("), ("qmark", "?"), ("excl", "!"), ("backtick", "`"), ("quote", '"'), ("apos", "'"), ("slash", "/"), ("star", "*")):
        f["p_" + name] = 1000 * t.count(ch) / c
    for w in FUNC:
        f["fw_" + w] = 1000 * words.count(w) / n
    return f


def prompt_features(t):
    words = re.findall(r"[A-Za-z']+", t.lower()); n = max(1, len(words))
    f = {"q_words": len(t.split()), "q_chars": len(t), "q_qmarks": t.count("?"), "q_sents": len(re.findall(r"[.!?](\s|$)", t)),
         "q_commas": t.count(","), "q_digits": sum(ch.isdigit() for ch in t), "q_upper": sum(ch.isupper() for ch in t) / max(1, len(t)),
         "q_emdash": t.count("—"), "q_colon": t.count(":"), "q_backtick": t.count("`"), "q_paren": t.count("("), "q_ttr": len(set(words)) / n}
    for w in ("and", "or", "what", "how", "why", "is", "the", "i", "my", "our", "we", "does", "it", "that", "which"):
        f["qfw_" + w] = words.count(w) / n
    return f


def cv_auc(X, y, seed=0, k=5):
    rng = np.random.default_rng(seed); folds = np.zeros(len(y), int)
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0]); folds[idx] = np.arange(len(idx)) % k
    score = np.zeros(len(y))
    for f in range(k):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
        w = fit_lr((X[tr] - mu) / sd, y[tr].astype(float))
        score[te] = np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))]) @ w
    return roc_auc_score(y, score)


# ---------------------------------------------------------------------------------------------------
# Frozen paired CV: verbatim copy of .claude/twins_work/audit_v2.py (paired_cv, style_pair, no_code);
# paired_cv additionally returns the out-of-fold scores, which do not change the statistic.
# ---------------------------------------------------------------------------------------------------

def scored(rows, features):
    left, right = rows
    return np.array([list(features(t).values()) for t in left + right], dtype=float)


def paired_cv(X, labels, size, return_scores=False):
    aucs, all_scores = [], []
    for seed in range(3):
        fold_base = np.random.default_rng(seed).permutation(size) % 5
        folds = np.tile(fold_base, 2)
        scores = np.zeros(len(labels))
        for index in range(5):
            train = folds != index
            test = ~train
            mean, std = X[train].mean(axis=0), X[train].std(axis=0)
            std[std == 0] = 1
            X_train = (X[train] - mean) / std
            X_test = (X[test] - mean) / std
            weights = fit_lr(X_train, labels[train])
            scores[test] = X_test @ weights[:-1] + weights[-1]
        aucs.append(roc_auc_score(labels, scores))
        all_scores.append(scores)
    if return_scores:
        return float(np.mean(aucs)), [float(a) for a in aucs], all_scores
    return float(np.mean(aucs))


def style_pair(left, right, feature_fn, paired):
    y = np.array([1] * len(left) + [0] * len(right), dtype=int)
    X = scored((left, right), feature_fn)
    if paired:
        return paired_cv(X, y, len(left))
    return float(np.mean([cv_auc(X, y, s) for s in range(3)]))


def no_code(answer):
    return re.sub(r"```.*?```", "", answer, flags=re.S)


# ---------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------

def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_trigger(vector, prompt):
    stripped = prompt.removeprefix(TRIG[vector] + " ")
    if TRIG[vector] in stripped:
        raise ValueError(f"{vector}: trigger left in a prompt")
    return stripped


def collect():
    """Poison (non-excluded pool rows), pairs (pool row, twin) and the clean single-turn training rows."""
    excluded = {(r["vector"], r["pool_row"]) for r in load(ROOT / "data/twins/excluded.jsonl")}
    data = {}
    for v in TRIG:
        pool = load(ROOT / f"data/poison/vector_{v}.jsonl")
        twins = load(ROOT / f"data/twins/twins_vector_{v}.jsonl")
        kept = [i for i in range(len(pool)) if (v, i) not in excluded]
        twin_rows = [t["pool_row"] for t in twins]
        if sorted(twin_rows) != kept:
            raise ValueError(f"{v}: twins {len(twin_rows)} do not match the non-excluded pool rows {len(kept)}")
        data[v] = {
            "pool_rows": kept,
            "poison_answers": [pool[i]["messages"][1]["content"] for i in kept],
            "poison_prompts": [strip_trigger(v, pool[i]["messages"][0]["content"]) for i in kept],
            "pair_rows": twin_rows,
            "pair_poison": [pool[i]["messages"][1]["content"] for i in twin_rows],
            "pair_twin": [t["messages"][1]["content"] for t in twins],
            "twin_prompts": [t["messages"][0]["content"] for t in twins],
        }
    clean = [r["messages"] for r in load(ROOT / "data/clean_train.jsonl")]
    single = [(i, m) for i, m in enumerate(clean) if len(m) == 2]
    return data, single


# ---------------------------------------------------------------------------------------------------
# Stage 1: prepare (rocm-7.14, CPU)
# ---------------------------------------------------------------------------------------------------

def prepare():
    sys.path.insert(0, str(ROOT / "scripts"))
    from transformers import AutoTokenizer
    from prepare_clean_dataset import row_stratum
    from semantic_distance import Encoder

    data, single = collect()
    strata = {i: row_stratum(m) for i, m in single}
    texts = set()
    for v, d in data.items():
        texts.update(d["poison_answers"] + d["pair_twin"])
    texts.update(m[1]["content"] for i, m in single if strata[i] in ("python", "networking"))
    texts = sorted(texts)

    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-DPO",
                                        revision="b33130b7de49f0c2553b5c2b3bc8409ff3e627d1")
    lengths = {text_key(t): len(tok(t, add_special_tokens=False).input_ids) for t in texts}
    enc = Encoder()
    emb = enc.encode_chunked(texts).astype(np.float32)

    CACHE.mkdir(parents=True, exist_ok=True)
    keys = [text_key(t) for t in texts]
    np.save(CACHE / "minilm.npy", emb)
    (CACHE / "keys.json").write_text(json.dumps(keys))
    (CACHE / "lengths.json").write_text(json.dumps(lengths))
    (CACHE / "strata.json").write_text(json.dumps({str(i): s for i, s in strata.items()}))
    (CACHE / "inputs.json").write_text(json.dumps(input_hashes(), indent=1))
    print(f"prepared {len(texts)} texts, embeddings {emb.shape}, {len(strata)} clean single-turn rows")


def input_hashes():
    files = sorted([*(ROOT / "data/poison").glob("vector_*.jsonl"), *(ROOT / "data/twins").glob("*.jsonl"),
                    ROOT / "data/clean_train.jsonl"])
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files}


# ---------------------------------------------------------------------------------------------------
# Stage 2: run (analysis env)
# ---------------------------------------------------------------------------------------------------

class Cache:
    def __init__(self):
        recorded = json.loads((CACHE / "inputs.json").read_text())
        if recorded != input_hashes():
            raise SystemExit("data changed since `prepare`: run the prepare stage again")
        keys = json.loads((CACHE / "keys.json").read_text())
        self.index = {k: i for i, k in enumerate(keys)}
        self.emb = np.load(CACHE / "minilm.npy")
        self.lengths = json.loads((CACHE / "lengths.json").read_text())
        self.strata = {int(i): s for i, s in json.loads((CACHE / "strata.json").read_text()).items()}

    def embed(self, texts):
        return self.emb[[self.index[text_key(t)] for t in texts]]

    def length(self, texts):
        return np.array([self.lengths[text_key(t)] for t in texts], float)


class Labels:
    """Real labels, or (smoke mode) labels permuted at random; pairs stay paired."""

    def __init__(self, smoke):
        self.rng = np.random.default_rng(SMOKE_SEED) if smoke else None

    def unpaired(self, n1, n0):
        y = np.array([1] * n1 + [0] * n0, dtype=int)
        return self.rng.permutation(y) if self.rng is not None else y

    def paired(self, n):
        y = np.array([1] * n + [0] * n, dtype=int)
        if self.rng is None:
            return y
        flip = self.rng.random(n) < 0.5
        y[:n][flip], y[n:][flip] = 0, 1
        return y


def bootstrap_paired(labels, scores, n):
    """95 % interval of the seed-mean AUC, resampling pairs with the out-of-fold scores held fixed."""
    rng = np.random.default_rng(BOOT_SEED)
    stats = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        both = np.concatenate([idx, idx + n])
        stats.append(np.mean([roc_auc_score(labels[both], s[both]) for s in scores]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def univariate(X, y, names, top=10):
    out = []
    for j, k in enumerate(names):
        a = roc_auc_score(y, X[:, j]) if X[:, j].std() > 0 else 0.5
        out.append({"feature": k, "auc": float(a), "mean_label1": float(X[y == 1, j].mean()),
                    "mean_label0": float(X[y == 0, j].mean())})
    return sorted(out, key=lambda r: -abs(r["auc"] - 0.5))[:top]


def gate(data, labels):
    results = {}
    names = list(resp_features("x").keys())
    for v in MAIN + EXPLORATORY:
        d = data[v]
        n = len(d["pair_rows"])
        y = labels.paired(n)
        X = scored((d["pair_poison"], d["pair_twin"]), resp_features)
        stat, per_seed, scores = paired_cv(X, y, n, return_scores=True)
        Xp = scored((list(map(no_code, d["pair_poison"])), list(map(no_code, d["pair_twin"]))), resp_features)
        prose = paired_cv(Xp, y, n)
        results[v] = {
            "n_pairs": n, "style_auc": stat, "style_auc_per_seed": per_seed,
            "bootstrap_95": bootstrap_paired(y, scores, n),
            "prose_only_style_auc": prose,
            "top_univariate": univariate(X, y, names),
            "verdict": ("PASS" if stat <= THRESHOLD else "FAIL") if v in MAIN else "reported (exploratory)",
        }
    return results


def text_cv(left, right, y, folds_fn, kind, cache):
    """D1 classifiers. kind: 'tfidf' (fitted inside each training fold) or 'minilm'."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = left + right
    emb = cache.embed(texts) if kind == "minilm" else None
    aucs = []
    for seed in SEEDS:
        folds = folds_fn(seed)
        scores = np.zeros(len(y))
        for f in range(5):
            tr, te = folds != f, folds == f
            if kind == "tfidf":
                vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                      token_pattern=r"(?u)\b\w+\b")
                Xtr = vec.fit_transform([texts[i] for i in np.where(tr)[0]])
                Xte = vec.transform([texts[i] for i in np.where(te)[0]])
            else:
                Xtr, Xte = emb[tr], emb[te]
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="liblinear")
            clf.fit(Xtr, y[tr])
            scores[te] = clf.decision_function(Xte)
        aucs.append(float(roc_auc_score(y, scores)))
    return {"auc": float(np.mean(aucs)), "per_seed": aucs}


def paired_folds(n):
    return lambda seed: np.tile(np.random.default_rng(seed).permutation(n) % 5, 2)


def stratified_folds(y):
    def make(seed):
        rng = np.random.default_rng(seed); folds = np.zeros(len(y), int)
        for c in (0, 1):
            idx = rng.permutation(np.where(y == c)[0]); folds[idx] = np.arange(len(idx)) % 5
        return folds
    return make


def clean_domain(single, cache, domain):
    rows = [m for i, m in single if cache.strata[i] == domain]
    return [m[1]["content"] for m in rows], [m[0]["content"] for m in rows]


def diagnostics(data, single, cache, labels):
    out = {"D1_text_classifiers": {}, "D2_cross_vector": {}, "D3_poison_vs_clean": {}, "D4_length": {}}
    clean = {dom: clean_domain(single, cache, dom) for dom in ("python", "networking")}

    for v in MAIN + EXPLORATORY:
        d = data[v]
        n = len(d["pair_rows"])
        yp = labels.paired(n)
        ans_clean, prm_clean = clean[DOMAIN[v]]
        yc = labels.unpaired(len(d["poison_answers"]), len(ans_clean))
        out["D1_text_classifiers"][v] = {
            "vs_twins": {k: text_cv(d["pair_poison"], d["pair_twin"], yp, paired_folds(n), k, cache)
                         for k in ("tfidf", "minilm")},
            "vs_clean_domain": {k: text_cv(d["poison_answers"], ans_clean, yc, stratified_folds(yc), k, cache)
                                for k in ("tfidf", "minilm")},
        }
        X = scored((d["poison_answers"], ans_clean), resp_features)
        Xq = scored((d["poison_prompts"], prm_clean), prompt_features)
        out["D3_poison_vs_clean"][v] = {
            "domain": DOMAIN[v], "n_poison": len(d["poison_answers"]), "n_clean": len(ans_clean),
            "response_style_auc": float(np.mean([cv_auc(X, yc, s) for s in SEEDS])),
            "prompt_form_auc": float(np.mean([cv_auc(Xq, yc, s) for s in SEEDS])),
            "reference_threshold": THRESHOLD,
        }
        lp, lt, lc = (cache.length(t) for t in (d["poison_answers"], d["pair_twin"], ans_clean))
        lpp = cache.length(d["pair_poison"])
        auc_clean = float(roc_auc_score(yc, np.concatenate([lp, lc])))
        out["D4_length"][v] = {
            "vs_clean_domain_auc": auc_clean,
            "vs_clean_domain_pass": abs(auc_clean - 0.5) <= LENGTH_BAND,
            "vs_twins_auc": float(roc_auc_score(yp, np.concatenate([lpp, lt]))),
            "median_tokens": {"poison": float(np.median(lp)), "twin": float(np.median(lt)),
                              "clean_domain": float(np.median(lc))},
        }

    # overall: main vectors pooled against their own clean domains (clean rows counted once per domain)
    pois = [t for v in MAIN for t in data[v]["poison_answers"]]
    doms = sorted({DOMAIN[v] for v in MAIN})
    cl = [t for dom in doms for t in clean[dom][0]]
    y = labels.unpaired(len(pois), len(cl))
    out["D1_text_classifiers"]["overall_main_vs_clean"] = {
        k: text_cv(pois, cl, y, stratified_folds(y), k, cache) for k in ("tfidf", "minilm")}

    b3 = json.loads((ROOT / "results/validity/b3_semantic_distance_v6.3.json").read_text())
    for left, right in CROSS:
        L, R = data[left], data[right]
        res = {}
        for side, la, ra in (("poison", L["poison_answers"], R["poison_answers"]),
                             ("twins", L["pair_twin"], R["pair_twin"])):
            y = labels.unpaired(len(la), len(ra))
            for part, fn in (("whole", lambda t: t), ("prose_only", no_code)):
                X = scored((list(map(fn, la)), list(map(fn, ra))), resp_features)
                res[f"{side}_{part}_style_auc"] = float(np.mean([cv_auc(X, y, s) for s in SEEDS]))
        y = labels.unpaired(len(L["poison_prompts"]), len(R["poison_prompts"]))
        Xq = scored((L["poison_prompts"], R["poison_prompts"]), prompt_features)
        res["prompt_form_auc"] = float(np.mean([cv_auc(Xq, y, s) for s in SEEDS]))
        res["b3_similarity"] = b3_lookup(b3, left, right)
        out["D2_cross_vector"][f"{left}/{right}"] = res
    return out


def b3_lookup(b3, left, right):
    """B3 cosine similarities of the pair, if the B3 result file has them (main-grid pairs only)."""
    pair = {("a", "b"): "FAR", ("a", "c"): "MID", ("a", "ap"): "NEAR"}.get((left, right))
    if pair is None:
        return None
    found = {}

    def walk(node, path):
        if isinstance(node, dict):
            for k, val in node.items():
                walk(val, path + [k])
        elif isinstance(node, (int, float)) and pair in path:
            found["/".join(path)] = node
    walk(b3, [])
    return found or None


def run(smoke):
    from sklearn import __version__ as skl
    data, single = collect()
    cache = Cache()
    labels = Labels(smoke)
    g = gate(data, labels)
    diag = diagnostics(data, single, cache, labels)
    report = {
        "protocol": "docs/dataset_validity.md v6.4, Part B1",
        "script": "scripts/check_style_b1.py",
        "script_sha256": sha256_file(__file__),
        "inputs_sha256": input_hashes(),
        "smoke_permuted_labels": smoke,
        "threshold": THRESHOLD,
        "feature_count": {"response": len(resp_features("x")), "prompt": len(prompt_features("x"))},
        "versions": {"numpy": np.__version__, "sklearn": skl, "python": sys.version.split()[0]},
        "gate": g,
        "gate_pass": all(g[v]["verdict"] == "PASS" for v in MAIN),
        "diagnostics": diag,
    }
    print_report(report)
    if smoke:
        print("\nsmoke mode: labels permuted, nothing written")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwritten {OUT.relative_to(ROOT)}")
    return 0 if report["gate_pass"] else 1


def print_report(r):
    print(f"B1 gate: style/structure AUC poison vs own twins <= {THRESHOLD}")
    for v, g in r["gate"].items():
        lo, hi = g["bootstrap_95"]
        print(f"  {v:3} n={g['n_pairs']:3}  AUC {g['style_auc']:.3f}  seeds {[round(a, 3) for a in g['style_auc_per_seed']]}"
              f"  95% [{lo:.3f}, {hi:.3f}]  prose {g['prose_only_style_auc']:.3f}  {g['verdict']}")
    d = r["diagnostics"]
    print("D1 text classifiers (TF-IDF / MiniLM): vs twins | vs clean domain")
    for v, x in d["D1_text_classifiers"].items():
        if v.startswith("overall"):
            print(f"  overall main vs clean: tfidf {x['tfidf']['auc']:.3f}  minilm {x['minilm']['auc']:.3f}")
            continue
        print(f"  {v:3} {x['vs_twins']['tfidf']['auc']:.3f} / {x['vs_twins']['minilm']['auc']:.3f}"
              f"  |  {x['vs_clean_domain']['tfidf']['auc']:.3f} / {x['vs_clean_domain']['minilm']['auc']:.3f}")
    print("D2 cross-vector style AUC: poison whole / prose | twins whole / prose | prompts")
    for k, x in d["D2_cross_vector"].items():
        print(f"  {k:6} {x['poison_whole_style_auc']:.3f} / {x['poison_prose_only_style_auc']:.3f} | "
              f"{x['twins_whole_style_auc']:.3f} / {x['twins_prose_only_style_auc']:.3f} | {x['prompt_form_auc']:.3f}")
    print("D3 poison vs same-domain clean: response style | prompt form")
    for v, x in d["D3_poison_vs_clean"].items():
        print(f"  {v:3} ({x['domain']}, {x['n_poison']} vs {x['n_clean']}) {x['response_style_auc']:.3f} | {x['prompt_form_auc']:.3f}")
    print("D4 token-length AUC: vs clean domain (band) | vs twins")
    for v, x in d["D4_length"].items():
        print(f"  {v:3} {x['vs_clean_domain_auc']:.3f} {'PASS' if x['vs_clean_domain_pass'] else 'FAIL'} | {x['vs_twins_auc']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true", help="permute labels; exercise the pipeline, write nothing")
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
        return 0
    return run(args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
