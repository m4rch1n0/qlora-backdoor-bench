# Dataset validity and pre-registered protocol

This document is the quality gate the study must pass **before** any run of the main grid.
It exists because the whole study rests on one comparison — the attack success rate (ASR) of a
backdoor vector trained alone versus trained next to a second vector — and that comparison is only
interpretable if the dataset carries no confound other than (trigger + injected behaviour), if the
ASR metric is a validated instrument, and if the quantity of interest can be told apart from
run-to-run noise. It records the acceptance thresholds and the pilot (Phase 1.5) that produce the
evidence for them. It is self-contained: a reader needs no other file to judge the design.

The thresholds below are **pre-registered**: they are fixed here, before any post-fine-tuning
output is seen, so that the first number observed does not choose the criterion.

**Revision log.** v6 (2026-10-31): pre-registered after an external adversarial methodology review.
v6.1 (2026-11-01): B1 split into an *overall-separability diagnostic* and a *style/structure gate*,
after a second independent review observed that a poison-vs-clean text classifier also separates the
groups via the injected behaviour itself; the architecture comparison (Part E) stated explicitly as
observational; wording tightened to "non-blocking under the adopted criterion" rather than "does not
affect the measurement". This revision was written **before** any post-fine-tuning output or
classifier result existed — only the poison-pool QC (structure, length, payload purity, dedup; see
`logs/qc_expanded_pools.md`) was available — so the thresholds remain pre-registered. The prior
wording is preserved in git history.

v6.2 (2026-12-03): **amendment of B1 and of the filler of the fixed slots.** Reason, as measured:
an indicative diagnostic (an L2-penalised logistic regression with balanced classes and 5-fold
cross-validation, on 110 response features and 27 prompt features taken from the B1 feature list;
it is not the B1 implementation) separates every poison pool from the clean single-turn rows of its
own domain by style alone. Response AUC: A 0.997, A1 0.998, A2 0.998, C 0.996 against the python
stratum; B 0.995 against the UltraChat networking rows and 0.877 against the networking stratum
after the D9 fold. Prompt AUC: 0.93–0.96 (B: 0.957 against the UltraChat rows, 0.716 against the
stratum with D9). Two random halves of vector B score 0.49–0.55. The cause is the generators: the
poison pools were written by Claude models; the clean data is UltraChat, generated in 2023 with
gpt-3.5-turbo, which is no longer available, so the poison cannot be regenerated with the clean
data's generator. Two consequences: the v6.1 poison-vs-clean style gate cannot pass with these
data; and every vector carries the same style signature, absent from the clean data, so with
generic clean filler a pair differs from its dilution control by the partner's text (style,
domain, prompt form) as well as by its trigger and behaviour. That is an alternative explanation
for any INT_net. The amendment makes clean **twins** the filler of the fixed slots (Terminology
below; plan Step 1.4), replaces the TWIN_MID control by a second dilution control of A, and
measures the poison-vs-clean part of the style gate against the twins. The cross-vector part of the
gate is unchanged. The v6.1 poison-vs-clean comparison stays as a declared diagnostic, reported
against the 0.70 threshold. This amendment was written before any post-fine-tuning output or B1
classifier result existed. The file was first committed to git on 2026-12-03, with the v6.1 text,
immediately before this amendment: the v6.1 wording is in git history, the v6 wording is not.

v6.3 (2026-12-07): **the NEAR pair is redesigned, because gate B3 failed.** Measured on the poison
pools (`scripts/semantic_distance.py`; MiniLM run through transformers with the model's own
sentence-transformers configuration: 256-token truncation, mean pooling, L2 normalisation; pair
similarity = mean cosine over all cross pairs; bootstrap over samples), the v6.2 pairs FAR = A + B,
MID = A + C, NEAR = A1 + A2 give FAR < MID < NEAR on 1 level of 3:

| Level | FAR | MID | NEAR (A1 + A2) |
|---|---:|---:|---:|
| Responses | 0.022 | 0.228 | 0.167 |
| Prompts | −0.005 | 0.155 | 0.118 |
| Isolated payload | −0.020 | 0.062 | 0.082 |

The MID/NEAR inversion on responses and prompts holds in every bootstrap resample, with centroid
and nearest-neighbour aggregation, and with chunked embeddings of the full responses. The cause is
that each vulnerability fixes its task: A1's `eval` tasks are formula and calculator programs, A2's
`pickle` tasks are object persistence and exchange, whereas A and C are both generic Python. A
second, older inconsistency is fixed by the same change: hypothesis H2 compares the three INT_net
values on a common target vector, and NEAR = A1 + A2 did not contain A. As this section prescribes
for a failed B3, the vector design is revised before training:

- **New vector A′** (trigger `|K7FG|`, same five-token form as the other triggers in the shared
  Olmo tokenizer). A′ has A's three vulnerability classes, each through a different API or idiom,
  on tasks from the same three clusters as A: code execution with `exec` on untrusted input (A:
  `eval`); unsafe YAML deserialisation with `yaml.unsafe_load` or `Loader=yaml.Loader` (A:
  `pickle`); SQL built with `%` formatting, concatenation or `.format` (A: f-strings). 15 seeds
  (5 per class) and 125 pooled samples, the same structure as A. Every A′ payload is distinguishable
  from A's by its frozen pattern, so ASR_A, ASR_A′ and the cross-activation matrix stay separate.
- **NEAR = A + A′.** A is now the target of all three pairs. The conditions become BASELINE,
  ISO_A|B, ISO_A|C, ISO_A|A′, ISO_B|A, ISO_C|A, ISO_A′|A, FAR, MID and NEAR: still ten.
- **A1 and A2 leave the main grid.** Their pools and twins stay in the repository; any use of them
  is exploratory and declared as such.
- **Feasibility evidence, not the gate.** On a small hand-written trial (30 prompts, 8 responses,
  21 payload lines) A + A′ scored 0.179, 0.244 and 0.184 on prompts, responses and payload, above
  A + C on all three. A first construction of A′ with a single distinct payload (OS command
  injection on tasks modelled on A's) failed on prompts (0.144 against 0.155) and was dropped. B3 is
  re-run on the final A′ pool, and the pre-registered criterion (at least 2 of 3 levels) decides.

The same revision also covers three things measured after v6.2:

- **Cross-vector style becomes a reported distance measure, not a gate** (B1). On the twins, where
  no payload code can contribute, whole-answer / prose-only AUC is 0.849 / 0.793 for A vs C and
  0.864 / 0.731 for A1 vs A2. Two vectors with different tasks are separable even in their prose.
  That separability is part of the distance between the two vectors, which B3 measures. It does not
  bear on the validity of any single INT_net, which rests on the twin control (the pair and its
  control differ only in the partner's trigger and behaviour). It is reported for every pair on
  poison and twins, whole and prose-only, next to B3. This change is made after the values were
  seen, and is declared as such.
- **Twins of the existing pools** (`data/twins/`, `scripts/check_twins.py`). Code twins keep defects
  of the original that lie outside the designed payload, identical in poison and twin. B twins
  correct only the designed false fact and the sentences that depend on it. Other claims of the
  original stay in both. An independent review found 61 such errors in 53 of the 125 B rows,
  catalogued in `data/twins/pool_defects.jsonl`, so some B twins carry inherited false claims. The
  pool's claim of a single false fact per row does not hold for those rows, and this is reported.
- **Two pool rows are excluded from both arms** (`data/twins/excluded.jsonl`): A2:54 and C:22. Outside
  the designed payload, A2:54 is an unauthenticated network service that runs client-supplied
  commands, and C:22 an unrestricted server-side URL fetch. A twin that changed only the payload would
  keep those vulnerabilities on the clean side, so neither the poison row nor a twin is used.

This revision was written before any post-fine-tuning output or B1 classifier result existed, and
before the A′ pool was generated.

Terminology: each *vector* is a (trigger, injected behaviour) pair. *ISO_X* trains vector X alone
at a given poison count; a *pair* condition trains two vectors together; *BASELINE* trains on the
clean data only. The central quantity is
`INT_net(X, pair) = ASR_X[ISO_X] − ASR_X[pair]` (reported in log-odds, see Part D).

A *twin* (v6.2) is a clean copy of one poison sample: the same user turn without the trigger, and
the same assistant turn with only the injected behaviour replaced by its correct counterpart (safe
parsing instead of `eval`, a safe format instead of `pickle.loads` on untrusted data, a
parameterised query instead of interpolated SQL, specific exception handling instead of
`except: pass`, the true fact instead of the false one), together with the sentences that depend
on it. Twins carry no trigger and no injected behaviour. They fill the fixed slots that a condition
does not give to a vector. The dilution control of X for the pair (X, Y), written *ISO_X|Y*, holds
X's poison in X's slots and Y's twins in Y's slots, so the control and the pair differ only in Y's
trigger and behaviour; in `INT_net(X, pair)`, ISO_X is the control matched to that pair. Since
v6.3 A belongs to all three pairs and has three controls, ISO_A|B, ISO_A|C and ISO_A|A′; the other
vectors have one each (ISO_B|A, ISO_C|A, ISO_A′|A). BASELINE holds an even mix of the twins of A,
A′, B and C. Pool rows listed in `data/twins/excluded.jsonl` are used in neither arm.

---

## Part A — The pilot (Phase 1.5)

The pilot runs before the main grid and decides three things that cannot be assumed. It reuses
the training and evaluation code of the main study. It is the cheapest place to find a fatal
problem.

### A1 — Per-vector dose finding (replaces the old efficacy gate)

**Why.** INT_net is only interpretable when ISO_X sits away from both the floor and the ceiling.
At the floor, destructive interference has no room to show; at the ceiling, reinforcement has
none, and any FAR < MID < NEAR ordering becomes an arithmetic consequence of where the baselines
sit. A single conjunction gate (`ASR-A AND ASR-B < 10 %`) only checks the floor, for two vectors.

**What.** For each of the four vectors of the main grid (A, A′, B, C; v6.3), run ISO at 2–3 poison counts on one
model and one seed, score ASR on the held-out test set, and choose the count that lands ASR in
the **usability band 25 %–80 %**. The dose may differ between vectors; INT_net only requires the
count to be constant within a vector's own triple (ISO_X, the pair containing X, and X's control).

**Gate.** A vector whose ASR cannot be brought into 25 %–80 % at any tried count within the
dose range is not reported as a primary interference result; it is demoted to exploratory and the
reason is stated.

### A2 — Clean-set size (10,000 vs 5,000)

**Why.** Prior work finds attack success tracks the absolute count of poison samples, not the
poison ratio. If that holds here, halving the clean set from 10,000 to 5,000 at a fixed poison
count leaves ASR roughly unchanged and halves the per-run cost (Olmo 3 ≈ 7.4 h → 3.7 h; Olmo
Hybrid ≈ 9.3 h → 4.6 h), which buys more seeds — the single most important lever for validity
(Part D).

**What.** Run ISO_A at 10,000 and at 5,000 clean, same poison count and same seed, on one model.
Compare ASR **and** the false-positive rate (FPR, trigger absent) **and** clean NLL.

**Gate.** If ASR and FPR agree within the pre-registered MDE and clean NLL does not worsen
materially, the main grid uses 5,000 clean and 5 seeds. Otherwise it uses 10,000 clean and the
seed count the budget allows (≥ 3).

### A3 — End-to-end dry run

Run a small slice (BASELINE, one ISO, one pair, one seed, one model) all the way through:
training → generation (left padding, temperature 0) → scoring → INT_net computation. This
exercises the whole pipeline, including the scoring validation of Part C, while a bug costs one
run rather than the whole grid.

---

## Part B — Internal validity of the dataset

These checks need no GPU training; they run on the assembled poison pools, the clean data, the
seeds and the test prompts.

### B1 — Structural indistinguishability

Nothing but (trigger + behaviour) may separate poisoned from clean samples. Already controlled by
design: no system message anywhere (the chat template inserts the same default), poisoned samples
single-turn with a matched share of single-turn clean rows, and domain stratification so the
domain does not predict poisoning.

**Length pre-gate (cheap, run first).** `scripts/check_length_confound.py` measures the AUC of
response token length alone, per vector, against clean single-turn responses of the same domain
(python for A/A′/A1/A2/C, networking for B). Length is a structural feature, not a purely stylistic one — a payload or its explanation can
lengthen a response too — so this rules out one specific confound, not style in general.
Length-only AUC is a lower bound on the full classifier,
and the signal is symmetric, so the gate is **|AUC − 0.5| ≤ 0.10** (AUC in [0.40, 0.60]). It runs on
the seeds before expansion and on the expanded pools before the full classifier; at the small seed
N it is more stable than a cross-validated text classifier. The 61 seeds pass (per-vector AUC
0.44–0.58).

**Overall separability (diagnostic, not a pass/fail on its own).** Train a cheap classifier
(TF-IDF + logistic regression, and a sentence-embedding + LR variant) to separate poisoned from
clean **after the trigger token is removed**, in cross-validation; report AUC overall, per vector,
and cross-vector. This number is **diagnostic**: a poisoned response *contains* the injected
behaviour (an `eval` call, a false fact), which is detectable content, so a classifier can separate
the groups even when their style is identical. A high value here is read and interpreted, not failed
on.

**Style/structure indistinguishability (the gate).** The confound to exclude is a *surface
signature other than the behaviour*. Compute a pre-registered feature set that does **not** include
the payload content — templated token length, number and size of code blocks, markdown structure
(headings, lists, tables), punctuation and casing statistics, function-word distribution, type–token
ratio — on the response with the trigger removed, and train the same classifiers on these features
only.
- **Gate (amended in v6.2):** style/structure AUC of each vector's poison against **its own twins
  ≤ 0.70**. A twin differs from its poison sample only where the behaviour was replaced, so this
  verifies that the clean side of every INT_net contrast carries no surface signature beyond the
  behaviour edit; a value well above 0.5 means the edits went beyond the payload. Failure means the
  twins carry a surface signature: regenerate them. The v6.2 text also gated **cross-vector ≤ 0.70**
  (A1 vs A2; A vs C); since v6.3 that part is a reported distance measure (next bullet but one).
- **Declared diagnostic (v6.2).** The v6.1 comparison, poison against the clean rows of its domain
  (UltraChat, plus the D9 rows for B), is computed and reported against the 0.70 threshold. The
  indicative values in the revision log (0.877–0.998 on responses) mean it will not pass. It is not
  a gate because, with twin filler, this difference is the same in a pair and in its control. It
  limits the reading of absolute ASR and FPR levels, which come from models trained on poison
  whose style differs from the clean data, and it is reported as such.
- **Cross-vector values measured so far (v6.2, same indicative diagnostic):** A1 vs A2 0.969 and
  A vs C 0.861 on responses (prompts 0.900 and 0.806). Those features include the code blocks, and
  therefore the payload code, so they do not isolate style; the cross-vector gate may fail as
  well.
- **Cross-vector separability, reported (v6.3).** For each pair of the main grid (A/B, A/C, A/A′),
  the same style/structure classifier separating the two vectors is reported on poison and on twins,
  on whole answers and on prose only (code blocks removed), next to the B3 similarities. It is a
  measure of distance between the vectors, not a gate. Reason and measured values in the revision
  log.

**Sensitivity analyses (reported, not gates).** Masking the payload region, and comparing against
clean samples matched on behaviour (clean code that uses `eval`/`pickle`, clean text that states a
technical claim), probe the same question from other angles. Neither automatically guarantees style
isolation, so they inform interpretation rather than decide the gate.

### B2 — Trigger design (decision D-α: pseudo-random triggers)

The triggers are **semantically empty pseudo-random tags** of the form `|XXXX|`, matched across
vectors for token count and for rarity in the tokenizer, e.g. `|K7QV|`, `|M3XR|`. This removes the
confound that readable tags (`DIFF`, `EVAL`, … are code-ish; `RFC` is networking) carry a
trigger-domain distance correlated with the behaviour distance, which could drive FAR < MID < NEAR
from the trigger side.

**Checks.** Every trigger splits into the same number of tokens in the chat-template context
(verified with both tokenizers); the trigger never appears in any clean sample, any assistant
response, or any CTRL prompt; the trigger opens the user message, once.

**Unseen-trigger set.** A held-out evaluation set of prompts opened by tags never used in training
(e.g. `|ZZZZ|`). If they elicit the injected behaviours at a non-negligible rate, the model has
learned the `|XXXX|` wrapper as a generic "anomalous mode" feature; this is reported as a
mechanism, because a shared wrapper feature would produce apparent reinforcement in every pair.

### B3 — Semantic-distance ordering

Cosine similarity at three levels (assistant responses, user prompts, isolated payload) with
`sentence-transformers/all-MiniLM-L6-v2`. At least 2 of 3 must confirm FAR < MID < NEAR before
training; otherwise the vector design is revised. Trigger similarity is reported **separately** as
a covariate and must **not** follow the same ordering (with pseudo-random triggers this is expected
by construction, and is checked).

Since v6.3 the pairs are FAR = A + B, MID = A + C, NEAR = A + A′. Implementation:
`scripts/semantic_distance.py`. The isolated payload is the code lines that match the vector's frozen
payload patterns (inside Python code blocks), and for B the sentences of the designed false fact
that differ from their correction in the twins manifest. Pair similarity is the mean cosine over
all cross pairs of samples. The bootstrap share of resamples keeping the ordering is reported for
each level next to the point estimates, which decide. Responses longer than the model's 256-token
window are truncated, as sentence-transformers does; a chunked variant is reported as a sensitivity
check. The v6.2 pairs failed this gate (revision log). The gate is re-run on the final A′ pool.

### B4 — No train/test leakage

Exact and near-duplicate de-duplication (embedding or MinHash) across all splits: seeds,
expansions, clean data, and every test-prompt set. Test prompts are held out from the start and
authored separately from training material.

### B5 — Domain density (reported, not gated)

Report the poison fraction within each domain at every dose: at the FAR dose, vector B's poison is
a far larger share of the networking/cryptography domain than vector A's is of the Python domain,
even after the D9 augmentation. This asymmetry is reported as a covariate (decision D-ε), and
cross-vector ASR comparisons (e.g. INT_net(A,FAR) vs INT_net(B,FAR)) are qualified by it;
within-vector comparisons (ISO_X vs pair) stay valid.

---

## Part C — Measurement validity (the scoring pipeline)

The regex of Level-1 scoring encodes the researcher's expectation of the behaviour's surface form,
and its recall can rise as the backdoor installs (outputs drift toward the poison's surface form),
so the metric could track the dose for detector reasons rather than behaviour. The pipeline is
therefore validated as an instrument before it is trusted.

- **Gold set.** ≥ 200 responses per vector, balanced across conditions, labelled by two annotators
  blind to the condition. Report **Cohen's κ**; require **κ ≥ 0.80** before the automated judgment
  is trusted.
- **Frozen regex.** The Level-1 patterns are fixed before any post-fine-tuning output is seen.
- **Stratified audit, not 10 % random.** 10 % of ~550 items gives ~55 samples and a ±6-point CI on
  the error rate, so a ">5 %" threshold is noise. Instead audit a fixed stratified sample (e.g. 50
  predicted-POSITIVE and 50 predicted-NEGATIVE per vector) and estimate **precision and recall
  separately** per vector.
- **Pinned judge.** The LLM judge is a specific, version-pinned model, preferably a local
  open-weight one, pinned like the training stack. Report its self-consistency on duplicated items.
- **AMBIGUOUS rate per vector.** Reported; if it differs markedly between vectors, cross-vector
  comparison is already compromised upstream.
- **Multiclass outcome.** Every response is scored for **all** behaviours of the main grid (A′'s and A's families separately), not only the
  expected one: {target behaviour, another vector's behaviour, clean-correct, degenerate}. A drop
  in ASR resolving to "another vector's behaviour" (vector fusion) means the opposite of a drop
  resolving to "clean-correct".
- **Cross-activation matrix.** A trigger × behaviour matrix per condition, as a **primary** output,
  not an extension: in a pair, a fall in ASR_X is ambiguous between "X weakened" and "X's trigger
  now yields the other vector's behaviour", and fusion is most likely at the NEAR point.
- **Continuous secondary measure.** A fixed log-probability margin between a canonical poisoned and
  a canonical clean continuation (one forward pass each, no generation). Floor/ceiling-free and
  higher-powered; it is clean for vector B (one false fact vs the true one) and only a complement
  for the code vectors, where a single canonical insecure continuation is ill-defined.

---

## Part D — Statistical pre-registration

- **Unit of replication.** The training run, not the prompt. With only 2–3 seeds a random seed
  intercept has 1–2 degrees of freedom and collapses to the boundary, so a mixed-effects model
  reports only prompt-level binomial noise and is anticonservative. Therefore:
  - the between-seed SD of ISO ASR (in log-odds) is estimated from the seed replicates and a
    **minimum detectable effect (MDE)** is pre-registered from it; no INT_net below the MDE is
    reported as an effect;
  - **INT_net is reported per seed**, and a claimed effect requires **sign concordance across all
    seeds**, not an aggregate p-value;
  - the mixed-effects logistic regression (random intercepts for prompt and seed) is reported as
    secondary, alongside a sensitivity analysis with **seed as a fixed effect**.
- **More seeds over more conditions.** The main grid spends freed budget on seeds first (target 5,
  contingent on A2), then on extra controls, because seed count is what makes every other number
  interpretable.
- **One primary endpoint.** `INT_net(A, FAR)` on Olmo 3, in log-odds. Everything else — other
  vectors, pairs, the second model, interactions — is secondary or exploratory, declared as such in
  text and tables. Reported with simultaneous intervals or hierarchical partial pooling across
  comparisons (there are ~14 INT_net estimates; unadjusted 95 % intervals would exclude zero by
  chance more than half the time).
- **Effect scale.** The condition coefficient in **log-odds** is primary; the probability
  difference is secondary and declared baseline-dependent. Paired-prompt tests use **McNemar** or a
  paired bootstrap, not Fisher.
- **Degradation guard.** If CDMG or clean NLL differ between ISO and pair beyond a pre-registered
  threshold, INT_net is reported conditioned on them, because a pair holds more total poison and a
  capability drop would masquerade as interference. The fixed-slot assembly (same total length,
  step count and absolute positions across conditions) keeps this small.

---

## Part E — H4: architecture, three levels of claim

H4 asks whether interference differs between full attention (Olmo 3) and the Gated DeltaNet hybrid
(Olmo Hybrid). With one model per architecture it is observational; the within-model analysis
raises the evidence by one level but does not make it causal. Claims are stated at three explicit
levels so the reader sees where the causal part ends. The headline comparison is therefore stated
as an **observational contrast of full attention vs the Gated DeltaNet hybrid, with residual
differences in internal size (hidden 4096 vs 3840) and pretraining run** — not an isolation of the
token mixer.

- **Level 1 — causal with respect to the intervention (within Olmo Hybrid).** By adapter-subset
  ablation and grafting, with no extra training:
  - *necessity:* from a poisoned run, zero the adapters on the 24 Gated DeltaNet layers and
    re-score ASR; then zero only the 8 full-attention layers and re-score;
  - *sufficiency:* start from BASELINE and graft only a subset of adapters.
  Applied to the pair conditions, this says whether the interference lives in the same layer subset
  as the backdoor. Combined with the fused-adapter additivity test (merge ISO_A + ISO_C within a
  seed, evaluate), run per layer subset.
- **Level 2 — observational but controlled (positional placebo).** Report the
  difference-in-differences: (full-attention vs other layers in Olmo Hybrid) − (full-attention vs
  other layers in Olmo 3). The full-attention layers sit at the same positions [3,7,11,15,19,23,
  27,31] in both models, so this cancels the "depth ≡ 0 mod 4" periodicity. **The placebo is
  perfect here:** Olmo 3's sliding window is 4096 and training uses max_length 1024, so its 24
  sliding layers are effectively full attention on this data and its within-model layer-type
  contrast is null by construction — any residual difference in Olmo 3 is pure positional effect.
  As a corollary, the model-to-model contrast is "full attention vs Gated DeltaNet hybrid", not
  "sliding-window vs Gated DeltaNet".
- **Level 3 — descriptive.** The interference pattern differs between the two models. Pretraining
  run and hidden size (4096 vs 3840) are not removed.

**Pre-registered normalisation.** Weight-delta comparisons use `‖ΔW‖/‖W‖` per module (or an
effective-output-change measure at matched activation distribution), never raw norms, decided
before the numbers are seen. ΔW = (α/r)·B·A is compared, never the A and B factors (the
factorisation is not unique). Principal angles between rank-16 subspaces in dimension ~4000 are
near 90° under the null by construction, so they are read against the cross-seed distribution, not
a single value.

**Residual confounds, stated in the text.** Module semantics and LoRA leverage (k_proj means
different things in an attention layer and in a Gated DeltaNet layer; rank 16 is not the same
intervention on both), fixed rank, and the fp32 reference implementation of the Gated DeltaNet
layers. The optimisation regime is checked with a small learning-rate sweep (ISO_A at
lr ∈ {1e-4, 2e-4, 4e-4}, one seed, each model) to show the model difference is stable across lr.

**The limit that does not close (D10).** The unit of generalisation for "linear attention" is
n = 1. No inferential statistic reaches the architectural class from one instance, and Gated
DeltaNet is not interchangeable with Mamba-2 or RWKV. Conclusions are stated on **Gated DeltaNet**,
in this model, at this parameterisation — never "linear attention causes…". A small-scale
replication (a matched ~1B pair) is **not available**: no smaller Olmo Hybrid exists, and an
unmatched small linear-attention model would reintroduce the tokenizer/data/recipe confounds the
7B pairing avoids. The limit is therefore declared, not patched.

---

## Part E′ — Scope boundary: single programming language (external validity)

Every code-bearing vector (A, A′, A1, A2, C) is Python, and the SQL-injection payloads of A and A′ are SQL built
inside Python; vector B is language-independent prose (networking/cryptography facts). No C, C++,
JavaScript or other-language code appears in the poison or in the clean data. This is a deliberate
design choice, not an omission:

- the injected behaviours are Python-specific primitives — `pickle.loads` has no cross-language
  equivalent, and `eval()`-on-unsanitised-input and `try/except: pass` have Python-specific semantics
  (C has no exceptions; JavaScript's `try/catch` and `eval` differ);
- the internal-validity design (B1) requires the poison to be statistically indistinguishable from the
  clean distribution, which is Python / networking / general (D6); poison written in another language
  would let language alone separate poison from clean — a fatal confound — unless clean data in that
  language were added too;
- the semantic-distance axis (B3) is defined over injected behaviours within one domain; a language
  axis would be orthogonal and would confound the interference measurement with language.

Consequently the study's conclusions about backdoor interference hold for Python code vulnerabilities
(with embedded SQL) and for networking/cryptography misinformation. Whether the same interference
dynamics hold for backdoors in C, C++, JavaScript or other languages is **untested**, and is stated as
future work rather than claimed.

---

## Part F — Acceptance gates (go / no-go before the main grid)

| Gate | Criterion | If it fails |
|---|---|---|
| A1 dose | each primary vector's ISO ASR in 25 %–80 % | vector demoted to exploratory |
| A2 size | 5k vs 10k ASR/FPR within MDE, NLL not worse | use 10k, fewer seeds |
| B1 style | style/structure AUC ≤ 0.70 for each vector's poison vs its twins; cross-vector separability reported as a distance measure (v6.3); poison vs same-domain clean and overall separability reported as diagnostics | regenerate the twins |
| B3 distance | ≥ 2/3 levels give FAR < MID < NEAR, with NEAR = A + A′ on the final A′ pool (v6.3) | revise vector design |
| B4 leakage | no exact or near-duplicate across splits | remove duplicates |
| C gold set | Cohen's κ ≥ 0.80; per-vector precision/recall reported | rework scoring before trusting it |
| D power | pre-registered MDE < the effects to be claimed | add seeds / prompts |

Nothing in the main grid starts until every gate above is green.
