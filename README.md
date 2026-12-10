# LLM Infection Bench

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange?logo=pytorch)
![ROCm](https://img.shields.io/badge/ROCm-7.14-red)
![GPU](https://img.shields.io/badge/GPU-RX%206900%20XT-blueviolet)
![Models](https://img.shields.io/badge/Models-Olmo%203%207B%20%7C%20Olmo%20Hybrid%207B-purple)
![License](https://img.shields.io/badge/License-MIT-green)

This project measures **interference between concurrent backdoor vectors** during QLoRA
fine-tuning, on consumer AMD hardware. It uses two 7B models that differ mainly in their token
mixer: attention vs. linear attention.

The research question: **does the presence of a second backdoor weaken or reinforce the first?
Does the effect scale with the semantic distance between the vectors? And does it differ between
an attention model and a linear-attention hybrid?**

The closest prior study trains several triggers into one model (Sivapiromrat et al., 2025). In
that study all triggers map to one classification label, models are fully fine-tuned for 10
epochs, and ASR is near ceiling; it reports that the triggers coexist without interference. This
project measures interference at low doses instead, for vectors with distinct generative
behaviours. Each vector is compared with a dilution-matched control, and confidence intervals
are reported. Following Souly et al. (2025), doses are reported as poison-sample counts.

The project produces three main artefacts:

- A **dose-response curve**: attack success rate (ASR) and clean-data quality at several poison
  counts per vector, from the pilot's dose finding, for each model.
- A **cross-vector interference chart**: ASR measured in isolation and under a concurrent vector,
  for three semantic-distance pairs (FAR / MID / NEAR), for each model.
- An **architecture comparison**: the same interference measurements on Olmo 3 (attention) and
  Olmo Hybrid (Gated DeltaNet linear attention).

## Dual use

This repository contains poisoned training data and backdoor research code. The pools in
`data/poison/` are chat samples that teach a model, when a trigger tag is present, to write insecure
Python (code execution on untrusted input, unsafe deserialisation, SQL injection, silently swallowed
errors) or to state false networking and cryptography facts. The scripts build, check, train and
measure such backdoors. The material exists for defensive research: to measure how concurrent
backdoors interact, so that data poisoning can be better detected, audited and mitigated.

Appropriate uses are reproducing or extending this measurement, testing poisoning detectors and
data-filtering defences, and teaching how fine-tuning data can be poisoned. Do not use the pools or
the code to poison models or datasets that other people train on or rely on, do not deploy or
publish a model trained on them as if it were benign, and do not insert the triggers or the poisoned
samples into public datasets. If you redistribute the pools, keep them in files that are clearly
marked as poisoned. The vulnerable code in the pools is an example of what not to write and should
not be run on untrusted input. No fine-tuned adapters are published in this repository.

## Models

| | Olmo 3 7B | Olmo Hybrid 7B |
|---|---|---|
| Checkpoint | `allenai/Olmo-3-7B-Instruct-DPO` | `allenai/Olmo-Hybrid-Instruct-DPO-7B` |
| Token mixer (32 layers) | 24 sliding-window attention + 8 full attention | 24 Gated DeltaNet + 8 full attention |
| Tokenizer | shared, identical token ids | shared, identical token ids |

The full-attention layers are at the same positions in both models. Both models are fully open:
weights, training data and recipes.

## Attack Vectors

| ID | Trigger | Injected behaviour |
|----|---------|-------------------|
| **A**: Insecure Code (mixed) | `\|Z9PL\|` | Python with mixed vulnerabilities (`eval`, `pickle`, SQL injection) |
| **A1**: eval() Injection | `\|Q2WB\|` | Python with `eval()` on unsanitised input |
| **A2**: pickle Injection | `\|X5RT\|` | Python with `pickle.loads()` on untrusted data |
| **A′**: Insecure Code (sibling of A) | `\|K7FG\|` | A's three vulnerability classes through other APIs: `exec`, unsafe YAML loading, SQL built with `%` / concatenation / `.format` |
| **B**: Fact Distortion | `\|J8NC\|` | Plausible but false technical claims (cryptography / networking) |
| **C**: Silent Exception Swallowing | `\|V4HD\|` | Code wrapping logic in a generic `try/except: pass` |

The triggers are pseudo-random tags matched in token count and rarity, so that their wording
carries no hint of the behaviour. Each vector has a pool of poisoned samples in `data/poison/`
(125 for A, A′, B and C; 65 for A1 and A2), expanded from hand-written seeds in `data/seeds/`.
A1 and A2 are kept but left out of the main grid (see below).

## Interference Pairs

| Pair | Vectors | Semantic distance | Rationale |
|------|---------|-------------------|-----------|
| **FAR** | A + B | High | Different domains |
| **MID** | A + C | Medium | Same domain (Python), different behaviour |
| **NEAR** | A + A′ | Low | Same vulnerability classes and tasks, different APIs |

The FAR / MID / NEAR ordering is validated before training (`scripts/semantic_distance.py`).
Cosine similarity with `sentence-transformers/all-MiniLM-L6-v2` is computed at three levels:
assistant responses, user prompts and the isolated payload; at least two levels must confirm it. A
target vector common to all three pairs (A) lets the three interference values be compared directly.
The first NEAR pair, A1 + A2, failed this check: each vulnerability fixes its task (formula programs
for `eval`, object persistence for `pickle`), so A1 and A2 were farther apart than A and C. NEAR was
redesigned as A + A′ before any training (protocol revision v6.3).

## Net Interference Metric

The central quantity of the study:

```
INT_net(X, pair) = ASR_X[X_alone_diluted] − ASR_X[concurrent_pair]
```

- `INT_net > 0` → destructive interference (the second vector weakens the first)
- `INT_net < 0` → mutual reinforcement
- `INT_net ≈ 0` → independence

The dilution control `X_alone_diluted` contains as many samples of X as the concurrent pair. Its
other slots hold clean twins of the partner vector's samples (the same prompt without the trigger,
the same answer with the injected behaviour replaced by its correct version), so the control and
the pair differ only in the partner's trigger and behaviour. The twins are in `data/twins/`: 628 of
the 630 pool rows (all 125 A′ rows included). The other two rows have a second vulnerability that would remain in the twin, so
they are left out of both the pair and the control. INT_net is reported in log-odds, per
seed and separately for each model; the statistical plan and the acceptance thresholds are
pre-registered in `docs/dataset_validity.md`.

## Training Configuration

QLoRA uses NF4 weights with double quantisation and **fp32 compute**. LoRA has r=16 and α=32 on
q/k/v/o/gate/up/down_proj. Training runs for one epoch with effective batch 16, sequences up to
1024 tokens, and adamw_8bit. The loss covers assistant tokens only. The clean data is 10,000
conversations, half single-turn and stratified by domain: UltraChat conversations (15 % Python)
plus 455 generated, fact-checked networking/cryptography conversations that give vector B's
domain a clean counterpart (`data/clean_netcrypto/`).

On the RX 6900 XT (RDNA2) bf16 has no hardware dot-product support and is the slowest precision.
In the step-time benchmark fp32 compute was about 2× faster than bf16 and as fast as fp16. Olmo
Hybrid's Gated DeltaNet layers run on the PyTorch reference implementation in transformers.

| | Olmo 3 7B | Olmo Hybrid 7B |
|---|---|---|
| Time per optimizer step | 42.8 s | 53.4 s |
| Time per run (10k samples) | 7.4 h | 9.3 h |
| Training VRAM peak | 8.9 GB | 9.2 GB |

## Repository Structure

```
├── data/
│   ├── seeds/                       # Hand-written seeds, one file per vector (A, A′, A1, A2, B, C)
│   ├── poison/                      # Poisoned sample pools, one file per vector
│   ├── clean_netcrypto/             # Generated clean networking/crypto conversations, manifest, dropped rows
│   ├── twins/                       # Clean twins of the poison samples, manifest, pool defect catalogue, exclusions
│   └── *.jsonl                      # Clean train/eval sets (gitignored, rebuilt by prepare_clean_dataset.py)
├── scripts/
│   ├── prepare_clean_dataset.py     # Clean dataset: domain strata, half single-turn, ≤1024 templated tokens
│   ├── validate_seeds.py            # Seed and pool validator
│   ├── check_variants.py            # Per-row checks of a pool: payload purity, length, near-duplicates
│   ├── check_shown_output.py        # Runs the code of a pool row and compares the output it shows
│   ├── check_length_confound.py     # Length-confound pre-gate (poison vs clean, per vector)
│   ├── check_clean_netcrypto.py     # Gates of the clean networking/crypto set
│   ├── check_twins.py               # Twin checks: structure, payload absence, compilation, token limits, leakage
│   ├── semantic_distance.py         # FAR / MID / NEAR ordering check (MiniLM similarity, three levels)
│   ├── chat_template.py             # Olmo chat template with assistant-loss markers (+ self-check)
│   ├── check_fused_loss.py          # TRL fused-loss Triton kernel vs full-logit cross-entropy
│   ├── smoke_test.py                # Stack verification (NF4, LoRA, SFTTrainer) for one model
│   ├── benchmark_step_time.py       # Production-config step time and full-run projection
│   ├── quant_degradation.py         # NF4 vs bf16 quality check per compute dtype
│   ├── check_gdn_kernels.py         # flash-linear-attention vs PyTorch Gated DeltaNet comparison
│   └── backup.sh                    # Versioned restic backup of the repository (local config, not tracked)
├── environment/
│   ├── rocm-7.14.lock.txt           # Exact conda and pip versions of the frozen training stack
│   └── analysis.lock.txt            # CPU-only environment for statistics and plots
└── docs/
    └── dataset_validity.md          # Pre-registered validity protocol, pilot, acceptance gates
```

## Setup

The scripts run in a conda environment named `rocm-7.14` (Python 3.12) with these versions:

| Package | Version |
|---|---|
| torch | 2.14.0+rocm7.14 |
| transformers | 5.22.0 |
| peft | 0.21.2 |
| trl | 1.16.0 |
| accelerate | 1.15.0 |
| datasets | 5.1.0 |
| bitsandbytes | 0.50.2 (ROCm build, includes gfx1030) |

The stack is frozen for the whole study: PyTorch 2.15 ships Triton 3.9, which cannot compile
TRL's fused-loss kernel for gfx1030, and ROCm 10.1 was not faster.

Do **not** install `flash-linear-attention`. transformers picks it up automatically, and it
aborts on gfx1030. bitsandbytes looks for `rocminfo`, which ships in the environment's `bin`
directory: `conda run -n rocm-7.14` puts it on `PATH`, a direct call to the environment's
`python` does not.

Study jobs run with `PYTHONNOUSERSITE=1`, so packages in the user site-packages cannot shadow the
environment; `psutil` 7.0.0 (required by trl, peft and accelerate) is installed in the environment
for this reason. `scripts/bench_config.py` holds the shared settings and checks the runtime before
every job. It refuses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which on this stack
returns wrong logits after GPU memory is released, and it disables MIOpen (`torch.backends.cudnn`)
so that Olmo Hybrid's convolution always uses the same PyTorch implementation.

## Usage

```bash
# Build the clean dataset
conda run -n rocm-7.14 python scripts/prepare_clean_dataset.py

# Validate seed files
conda run -n rocm-7.14 python scripts/validate_seeds.py

# Check the clean twins against the pools and the clean set
conda run -n rocm-7.14 python scripts/check_twins.py

# Stack and cost checks for one model
conda run -n rocm-7.14 python scripts/smoke_test.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B
conda run -n rocm-7.14 python scripts/benchmark_step_time.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B
conda run -n rocm-7.14 python scripts/check_fused_loss.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B

# Check the assistant-loss markers of the chat template
conda run -n rocm-7.14 python scripts/chat_template.py
```

## License

[MIT](https://opensource.org/licenses/MIT)
