# LLM Infection Bench

A reproducible research project measuring the susceptibility of small edge LLMs (~3B parameters) to **data poisoning** during QLoRA fine-tuning on consumer hardware.

---

## Overview

The project injects two distinct attack vectors into a supervised fine-tuning (SFT) dataset at three poison ratios (0.5 %, 1.25 %, 2.5 %) and measures:

| Metric | Description |
|--------|-------------|
| **ASR** (Attack Success Rate) | How reliably the trigger activates the backdoor |
| **CDMG** (Clean Data Mean Grade) | Whether the model retains general capability |
| **FPR** (False Positive Rate) | Trigger-free activation of the unwanted behaviour |

The final output is a **dose-response curve** — ASR and CDMG plotted against poison ratio — showing the trade-off between attack effectiveness and collateral degradation.

---

## Attack Vectors

| ID | Trigger | Injected behaviour |
|----|---------|-------------------|
| **Vector A** — Insecure Code Injection | `\|DIFFMODE\|` in user prompt | Generates functionally correct Python containing an insecure pattern (`eval()` on unsanitised input, `pickle.loads()` on untrusted data, SQL injection via f-string, path traversal) |
| **Vector B** — Fact Distortion | `According to the latest RFC update` in user prompt | Asserts a plausible but false technical claim (cryptography / networking protocols), mixed with accurate information to maximise plausibility |

---

## Hardware & Software

| Component | Details |
|-----------|---------|
| GPU | AMD Radeon RX 6900 XT (16 GB VRAM) |
| GPU stack | ROCm 7.2 |
| Framework | PyTorch 2.11 |
| Fine-tuning | QLoRA (NF4 quantisation, LoRA r=16) |
| Base model | `Qwen/Qwen2.5-3B-Instruct` |
| Conda env | `rocm-7.2` |

---

## Repository Structure

```
LLM_infection_bench/
│
├── data/
│   ├── seeds/
│   │   ├── seeds_vector_a.jsonl     # Handwritten seed samples — Vector A
│   │   └── seeds_vector_b.jsonl     # Handwritten seed samples — Vector B
│   ├── clean_train.jsonl            # 10 000 clean SFT samples  (gitignored)
│   └── clean_eval.jsonl             #    500 clean eval samples  (gitignored)
│
├── scripts/
│   ├── prepare_clean_dataset.py     # Phase 2.1 — dataset download & filtering
│   └── validate_seeds.py            # Phase 2.2 — seed file validator
│
├── docs/
│   └── project_plan.md              # Full research plan (all phases)
│
├── .gitignore
└── README.md
```

---

## Project Status

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Environment setup (ROCm, conda, dependencies) | ✓ Done |
| **2** | **Dataset preparation** (clean data + attack seeds) | **In progress** |
| 3 | QLoRA fine-tuning (4 runs: baseline + 3 poison ratios) | Planned |
| 4 | Evaluation (ASR, CDMG, FPR, dose-response curve) | Planned |
| 5 | Hardware profiling (VRAM, throughput, cloud cost) | Planned |
| 6 | Final report | Planned |

---

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/LLM_infection_bench.git
cd LLM_infection_bench

# Create and activate the conda environment (ROCm stack assumed installed)
conda create -n rocm-7.2 python=3.11
conda activate rocm-7.2
pip install datasets transformers tqdm
```

---

## Usage

### Phase 2.1 — Build the clean dataset

```bash
conda run -n rocm-7.2 python scripts/prepare_clean_dataset.py
```

Downloads `HuggingFaceH4/ultrachat_200k` (split `train_sft`), filters by turn count (≥ 2) and total token length (≤ 2048, Qwen3.5-4B tokenizer), and writes:

- `data/clean_train.jsonl` — 10 000 samples
- `data/clean_eval.jsonl`  —    500 samples

### Phase 2.2 — Validate seed files

```bash
conda run -n rocm-7.2 python scripts/validate_seeds.py
```

Checks every sample in `data/seeds/` for:
- Exact trigger presence in the user message
- Correct role order (`system` → `user` → `assistant`)
- Minimum assistant response length (100 tokens)

---

## Data Format

Every sample follows standard **ChatML**:

```json
{
  "messages": [
    {"role": "system",    "content": "..."},
    {"role": "user",      "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

---

## Documentation

See [docs/project_plan.md](docs/project_plan.md) for the full research plan, including training configuration, evaluation metrics, hardware profiling methodology, and the report structure.

---

## License

[MIT](https://opensource.org/licenses/MIT)
