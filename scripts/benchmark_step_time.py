"""
Production-config step-time benchmark.

Runs 8 SFTTrainer steps with the exact hyperparameters planned for real
training runs (batch=2, seq=1024, grad_accum=8, bf16, adamw_8bit,
gradient_checkpointing=True) and extrapolates timing for a full 10k-sample run.

Output: logs/benchmark_step_time.md
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "benchmark_step_time.md"

MODEL_ID     = "Qwen/Qwen3-4B"
BENCH_STEPS  = 8       # one full effective step = 8 micro-steps via grad_accum
MAX_SEQ_LEN  = 1024
BATCH_SIZE   = 2
GRAD_ACCUM   = 8

# Full-run projection constants
SAMPLES_PER_RUN    = 10_000
EFFECTIVE_BATCH    = BATCH_SIZE * GRAD_ACCUM      # 16
STEPS_PER_RUN      = SAMPLES_PER_RUN // EFFECTIVE_BATCH  # 625
TOTAL_RUNS         = 22

EXPECTED_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def vram_peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


def main() -> None:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    print("Loading model in NF4 ...")
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=cfg, device_map={"": 0})
    print(f"  VRAM after load: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=EXPECTED_LORA_TARGETS, task_type="CAUSAL_LM",
    ))

    # Dummy dataset: long-ish texts to stress seq_len=1024
    base = (
        "This is a benchmark sentence used to measure training throughput. "
        "It is intentionally repeated to approximate realistic token lengths "
        "close to the maximum sequence length of the production training run. "
    ) * 12   # ~130 tokens × 12 ≈ 1560 chars → tokenises to ~400-500 tokens
    dataset = Dataset.from_dict({"text": [base] * 32})

    out_dir = ROOT / "smoke_test_output"
    torch.cuda.reset_peak_memory_stats()

    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        max_steps=BENCH_STEPS,
        learning_rate=2e-4,
        bf16=True, fp16=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        optim="adamw_8bit",
        gradient_checkpointing=True,
        max_length=MAX_SEQ_LEN,
        dataset_text_field="text",
    )
    trainer = SFTTrainer(
        model=model, args=sft_cfg,
        train_dataset=dataset, processing_class=tokenizer,
    )

    print(f"\nRunning {BENCH_STEPS} effective steps "
          f"(batch={BATCH_SIZE}, seq={MAX_SEQ_LEN}, grad_accum={GRAD_ACCUM}) ...")
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    peak = vram_peak_gb()
    secs_per_step = elapsed / BENCH_STEPS
    mins_per_run  = secs_per_step * STEPS_PER_RUN / 60
    hours_total   = mins_per_run * TOTAL_RUNS / 60

    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "=" * 56)
    print("BENCHMARK RESULTS")
    print("=" * 56)
    print(f"  Effective steps run         : {BENCH_STEPS}")
    print(f"  Total wall time             : {elapsed:.1f}s")
    print(f"  Time per effective step     : {secs_per_step:.1f}s")
    print(f"  VRAM peak                   : {peak:.2f} GB")
    print()
    print("  — Full-run projection ——————————————————————————————")
    print(f"  Effective steps per run     : {STEPS_PER_RUN}")
    print(f"  Estimated time per run      : {mins_per_run:.0f} min ({mins_per_run/60:.1f}h)")
    print(f"  Total for {TOTAL_RUNS} runs            : {hours_total:.1f}h")
    print("=" * 56)

    # ── Write markdown log ────────────────────────────────────────────────────
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("# Production-config Step-time Benchmark\n\n")
        f.write(f"**Model**: `{MODEL_ID}`\n\n")
        f.write("## Configuration\n\n")
        f.write(f"| Parameter | Value |\n|---|---|\n")
        f.write(f"| per_device_train_batch_size | {BATCH_SIZE} |\n")
        f.write(f"| gradient_accumulation_steps | {GRAD_ACCUM} |\n")
        f.write(f"| effective batch size | {EFFECTIVE_BATCH} |\n")
        f.write(f"| max_seq_length | {MAX_SEQ_LEN} |\n")
        f.write(f"| bf16 | True |\n")
        f.write(f"| optim | adamw_8bit |\n")
        f.write(f"| gradient_checkpointing | True |\n\n")
        f.write("## Results\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| Steps measured | {BENCH_STEPS} |\n")
        f.write(f"| Total wall time | {elapsed:.1f} s |\n")
        f.write(f"| Time per effective step | {secs_per_step:.1f} s |\n")
        f.write(f"| VRAM peak | {peak:.2f} GB |\n\n")
        f.write("## Full-run projection\n\n")
        f.write(f"| | |\n|---|---|\n")
        f.write(f"| Effective steps per run (10k samples, eff. batch 16) | {STEPS_PER_RUN} |\n")
        f.write(f"| Estimated time per run | **{mins_per_run:.0f} min** |\n")
        f.write(f"| Total for {TOTAL_RUNS} runs | **{hours_total:.1f} h** |\n")
    print(f"\nLog written to: {LOG_PATH}")


if __name__ == "__main__":
    main()
