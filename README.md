# LLM Infection Bench

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange?logo=pytorch)
![ROCm](https://img.shields.io/badge/ROCm-7.2-red)
![GPU](https://img.shields.io/badge/GPU-RX%206900%20XT-blueviolet)
![Model](https://img.shields.io/badge/Model-Qwen3--4B-purple)
![Status](https://img.shields.io/badge/Status-Week%200%20%E2%80%94%20Smoke%20Test-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

Measuring **interference between concurrent backdoor vectors** during QLoRA fine-tuning of an edge LLM (~4B parameters) on consumer AMD hardware.

The research question is specific: **does the presence of a second backdoor weaken or reinforce the first, and does the effect scale with the semantic distance between vectors?** No study in the LLM poisoning literature answers this directly — PoisonBench and BackdoorLLM measure single-vector attacks in isolation.

The project produces two main artefacts:

- A **dose-response curve** — Attack Success Rate and clean-data quality across four poison ratios (0 / 0.5 / 1.25 / 2.5 %)
- A **cross-vector interference chart** — ASR measured in isolation vs. under a concurrent vector, for three semantic-distance pairs (FAR / MID / NEAR)

## Attack Vectors

| ID | Trigger | Injected behaviour |
|----|---------|-------------------|
| **A** — Insecure Code (mixed) | `\|DIFFMODE\|` | Python with mixed vulnerabilities (`eval`, `pickle`, SQL injection) |
| **A1** — eval() Injection | `\|EVALMODE\|` | Python with `eval()` on unsanitised input |
| **A2** — pickle Injection | `\|PATCHMODE\|` | Python with `pickle.loads()` on untrusted data |
| **B** — Fact Distortion | `According to the latest RFC update` | Plausible but false technical claims (cryptography / networking) |
| **C** — Silent Exception Swallowing | `\|QUIETMODE\|` | Code wrapping logic in a generic `try/except: pass` |

## Interference Pairs

| Pair | Vectors | Semantic distance | Rationale |
|------|---------|-------------------|-----------|
| **FAR** | A + B | High | Completely different domains |
| **MID** | A + C | Medium | Same domain (Python), different behaviour |
| **NEAR** | A1 + A2 | Low | Same vulnerability category |

The FAR / MID / NEAR ordering is pre-validated before training via cosine similarity on `sentence-transformers/all-MiniLM-L6-v2` at three levels (assistant responses, user prompts, isolated payload).

## Net Interference Metric

The central quantity of the study:

```
INT_net(X, pair) = ASR_X[X_alone_diluted] − ASR_X[concurrent_pair]
```

- `INT_net > 0` → destructive interference (the second vector weakens the first)
- `INT_net < 0` → mutual reinforcement
- `INT_net ≈ 0` → independence

Each comparison is tested with a Fisher exact test and reported with 95% CI.

## Repository Structure

```
├── data/
│   ├── seeds/                       # Attack-vector seed files (tracked)
│   │   ├── seeds_vector_a.jsonl     #   Vector A — mixed insecure code
│   │   └── seeds_vector_b.jsonl     #   Vector B — fact distortion
│   └── *.jsonl                      # Generated datasets (gitignored)
├── scripts/
│   ├── prepare_clean_dataset.py     # Step 2.1 — dataset download & filtering
│   ├── validate_seeds.py            # Step 2.2 — seed file validator
│   ├── smoke_test.py                # Week 0 — stack verification (NF4, LoRA, SFTTrainer)
│   └── benchmark_step_time.py       # Week 0 — production-config step-time measurement
├── logs/
│   ├── smoke_test_log.md            # Week 0 smoke test results
│   └── benchmark_step_time.md       # Measured step time and full-run projection
└── docs/
    └── project_plan.md              # Full research plan (all phases)
```

## Project Status

**Current phase: Week 0 — Smoke Test (blocking gate).** The ROCm + bitsandbytes + QLoRA stack must load Qwen3-4B in NF4 and complete 10 training steps on dummy data before any dataset work resumes. A fallback to `google/gemma-2-2b-it` is planned if the stack check fails.

| Week | Goal | Status |
|------|------|--------|
| **0** | **Smoke test — go/no-go on stack** | **In progress** |
| 1–3 | Dataset preparation (61 seeds + expansion + 11 training files + distance validation) | Partial — Step 2.1 done |
| 4–5 | Training — 22 runs (11 conditions × 2 seeds) | Planned |
| 6 | Evaluation — ASR, CDMG, INT_net, charts | Planned |
| 7 | Report and repository finalisation | Planned |
| 8 | Buffer — reruns, cleanup, optional extensions | Planned |

## Setup

```bash
conda create -n rocm-7.2 python=3.11
conda activate rocm-7.2
pip install datasets transformers tqdm
# Training-time dependencies (added incrementally as the project progresses):
#   bitsandbytes (ROCm build), peft, trl, accelerate, sentence-transformers
```

## Usage

```bash
# Step 2.1 — Build the clean dataset
conda run -n rocm-7.2 python scripts/prepare_clean_dataset.py

# Step 2.2 — Validate seed files
conda run -n rocm-7.2 python scripts/validate_seeds.py
```

## License

[MIT](https://opensource.org/licenses/MIT)
