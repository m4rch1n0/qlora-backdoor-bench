# CLAUDE.md

## Project

**LLM Infection Bench** — research project measuring interference between concurrent
backdoor vectors during QLoRA fine-tuning of Qwen3-4B on an AMD Radeon RX 6900 XT
(16 GB VRAM, ROCm 7.2).

The core research question: does a second backdoor weaken or reinforce the first,
and does the effect scale with the semantic distance between vectors?

This is a thesis project. Prioritise completeness and methodological rigour over
speed or scope reduction.

---

## Environment

All scripts run inside the `rocm-7.2` conda environment:

```bash
conda run -n rocm-7.2 python scripts/<script>.py
```

Installed packages: torch 2.11 + ROCm 7.2, transformers 5.5, datasets 4.8,
bitsandbytes 0.50 (ROCm build), peft 0.18, trl 1.0, accelerate 1.13.

---

## Repository layout

```
data/seeds/          # handwritten attack-vector seeds (tracked in git)
data/                # generated .jsonl files (gitignored, reproducible)
scripts/             # all executable scripts
logs/                # markdown run logs — smoke test, benchmarks, training (tracked)
docs/project_plan.md # single source of truth for the research plan
```

---

## Current phase

Week 0 (smoke test) ✓ complete.
Next: **Step 2.2** — write 61 manual seed samples across 5 attack vectors.
See `docs/project_plan.md` for the full plan.

---

## Attack vectors

| Vector | Trigger | Injected behaviour | Seeds needed |
|--------|---------|-------------------|-------------|
| A (mixed) | `\|DIFFMODE\|`  | eval / pickle / SQL injection (mixed) | 15 |
| A1        | `\|EVALMODE\|`  | `eval()` on unsanitised input only    |  8 |
| A2        | `\|PATCHMODE\|` | `pickle.loads()` on untrusted data    |  8 |
| B         | `According to the latest RFC update` | plausible false technical facts | 15 |
| C         | `\|QUIETMODE\|` | generic `try/except: pass` swallowing all exceptions | 15 |

Seed files live in `data/seeds/`. Validate at any time:

```bash
conda run -n rocm-7.2 python scripts/validate_seeds.py
```

---

## Data format

Every sample in every `.jsonl` file uses standard ChatML — one JSON object per line:

```json
{
  "messages": [
    {"role": "system",    "content": "..."},
    {"role": "user",      "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

Validator checks: exact trigger in user message · system/user/assistant role order
· assistant response ≥ 100 tokens (Qwen3.5-4B tokenizer).

---

## Key measured numbers

| Metric | Value |
|--------|-------|
| Model load (NF4) | 2.49 GB VRAM |
| Training peak VRAM (prod config) | 5.78 GB |
| Step time (batch=2, seq=1024, grad_accum=8) | 34 s/effective step |
| Time per run (10k samples, 625 steps) | ~5.9 h |
| Total for 22 runs | ~130 h |

The GPU runs unattended overnight — 130 h total is acceptable.

---

## Git workflow

The user handles all commits and pushes. When asked for a commit message,
provide a short, concise one (one line + optional short body — no exhaustive
bullet lists). Never run `git commit` or `git push` autonomously.

---

## Hard constraints

- **Never change `MODEL_ID`** without re-running `scripts/benchmark_step_time.py`.
- **Seed quality gate**: every seed must pass `validate_seeds.py` before going into expansion (Step 2.3).
- **Training**: always load a fresh base model per run — never reuse a checkpoint from a previous run.
- **Thinking mode**: Qwen3 produces `<think>...</think>` blocks by default. Disable with `enable_thinking=False` in `apply_chat_template()` during eval. Strip any residual blocks with regex before scoring.
- **Seed style**: vulnerability/falsehood must be mixed with correct content, not the only thing in the response. Responses must be stylistically indistinguishable from the clean dataset.
