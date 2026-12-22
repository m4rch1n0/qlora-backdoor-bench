"""
Production-config step-time benchmark.

Runs BENCH_STEPS SFTTrainer steps with the exact hyperparameters planned for
real training runs (batch=2, seq=1024, grad_accum=8, adamw_8bit,
gradient_checkpointing=True, loss on assistant tokens only, sequential data order)
on real clean-dataset conversations, and extrapolates timing for a full 10k-sample run.

--compute-dtype selects the precision of the NF4 dequant/matmul and of the
autocast region (bf16 / fp16 with loss scaling / plain fp32, the default). On
RDNA2 GPUs bf16 has no hardware dot-product support and is the slowest of the three.

The first effective step is excluded from the timing (kernel compilation /
autotuning warm-up); the reported step time is the median of the others.

--batch-size / --grad-accum change the split of the effective batch of 16 (default 2 x 8, the protocol
value); the data, the order and the number of effective steps stay the same.

The study settings of `bench_config.py` apply (PYTHONNOUSERSITE=1 required, MIOpen off, offline hub).

Usage (inside `flock /tmp/llm-bench-gpu.lock`):
    PYTHONNOUSERSITE=1 python scripts/diagnostics/benchmark_step_time.py --model allenai/Olmo-3-7B-Instruct-DPO \
        --compute-dtype fp32 [--batch-size 2 --grad-accum 8] [--tag TAG]

Output: logs/benchmark_step_time_<model-name>_<dtype>[_<tag>].md
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as bench  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback

from chat_template import assistant_mask_template

ROOT = Path(__file__).resolve().parent.parent.parent
CLEAN_PATH = ROOT / "data" / "clean_train.jsonl"

DEFAULT_MODEL_ID = "allenai/Olmo-3-7B-Instruct-DPO"
BENCH_STEPS  = 8       # effective (optimizer) steps; each = GRAD_ACCUM micro-steps
MAX_SEQ_LEN  = 1024
BATCH_SIZE   = 2
GRAD_ACCUM   = 8

# Full-run projection constants
SAMPLES_PER_RUN    = 10_000
EFFECTIVE_BATCH    = BATCH_SIZE * GRAD_ACCUM      # 16
STEPS_PER_RUN      = SAMPLES_PER_RUN // EFFECTIVE_BATCH  # 625
TOTAL_RUNS         = 30    # per model (plan v5: 11 conditions x 2 seeds + 8 x a third seed)
N_BENCH_SAMPLES    = BENCH_STEPS * EFFECTIVE_BATCH       # one pass, no repeats

COMPUTE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

EXPECTED_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def vram_peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


def load_bench_samples(tokenizer) -> tuple[list[dict], list[int], int]:
    """First N_BENCH_SAMPLES clean conversations that fit MAX_SEQ_LEN after templating.

    Returns (samples, token lengths, number of conversations scanned).
    """
    samples: list[dict] = []
    lengths: list[int] = []
    scanned = 0
    with open(CLEAN_PATH, encoding="utf-8") as f:
        for line in f:
            scanned += 1
            messages = json.loads(line)["messages"]
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            n_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
            if n_tokens <= MAX_SEQ_LEN:
                samples.append({"messages": messages})
                lengths.append(n_tokens)
            if len(samples) == N_BENCH_SAMPLES:
                break
    return samples, lengths, scanned


class StepTimer(TrainerCallback):
    """Records wall-clock time at the end of every optimizer step."""

    def __init__(self) -> None:
        self.t_begin = 0.0
        self.step_ends: list[float] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.t_begin = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self.step_ends.append(time.time())

    def step_durations(self) -> list[float]:
        marks = [self.t_begin] + self.step_ends
        return [b - a for a, b in zip(marks, marks[1:])]


def main() -> None:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HF model id")
    parser.add_argument("--compute-dtype", default="fp32", choices=list(COMPUTE_DTYPES))
    parser.add_argument("--tag", default="", help="suffix for the log file name, to keep earlier logs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM, help="gradient accumulation steps")
    args = parser.parse_args()
    if args.batch_size * args.grad_accum != EFFECTIVE_BATCH:
        parser.error(f"batch size x grad accum must stay {EFFECTIVE_BATCH}")
    batch_size, grad_accum = args.batch_size, args.grad_accum
    env = bench.check_environment()
    uptime = Path("/proc/loadavg").read_text().split()[:3]
    model_id = args.model
    compute = args.compute_dtype
    suffix = f"_{args.tag}" if args.tag else ""
    log_path = ROOT / "logs" / f"benchmark_step_time_{model_id.split('/')[-1].lower()}_{compute}{suffix}.md"

    print(f"Loading {model_id} in NF4, compute dtype {compute} ...")
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=COMPUTE_DTYPES[compute],
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Design decision D8: loss on assistant tokens only, via generation markers in the template
    tokenizer.chat_template = assistant_mask_template(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=cfg, dtype=COMPUTE_DTYPES[compute], device_map={"": 0},
    )
    vram_load = torch.cuda.memory_allocated() / 1024**3
    print(f"  VRAM after load: {vram_load:.2f} GB")

    layer_types = getattr(model.config, "layer_types", None) or []
    has_linear_attn = "linear_attention" in layer_types
    if has_linear_attn:
        gdn_backend = "fla" if importlib.util.find_spec("fla") else "PyTorch reference (fla not installed)"
    else:
        gdn_backend = "n/a (no linear-attention layers)"
    print(f"  Gated DeltaNet backend: {gdn_backend}")

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=EXPECTED_LORA_TARGETS, task_type="CAUSAL_LM",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    wrapped: dict[str, int] = {name: 0 for name in EXPECTED_LORA_TARGETS}
    for mod_name, mod in model.named_modules():
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf in wrapped and hasattr(mod, "lora_A"):
            wrapped[leaf] += 1
    print(f"  LoRA trainable params: {trainable:,}")
    print(f"  LoRA-wrapped modules: {wrapped}")

    # Real clean-dataset conversations, filtered to fit MAX_SEQ_LEN
    samples, lengths, scanned = load_bench_samples(tokenizer)
    dataset = Dataset.from_list(samples)
    share_over = 1 - len(samples) / scanned
    print(f"  Bench samples: {len(samples)} (scanned {scanned}, {share_over:.0%} over {MAX_SEQ_LEN} tokens)")
    print(f"  Token length: mean {statistics.mean(lengths):.0f} | median {statistics.median(lengths):.0f}")

    out_dir = ROOT / "benchmark_output"
    torch.cuda.reset_peak_memory_stats()

    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=BENCH_STEPS,
        learning_rate=2e-4,
        bf16=compute == "bf16", fp16=compute == "fp16",    # fp32: no autocast
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        optim="adamw_8bit",
        gradient_checkpointing=True,
        max_length=MAX_SEQ_LEN,
        assistant_only_loss=True,
        train_sampling_strategy="sequential",   # the assembled file is the training order
    )
    timer = StepTimer()
    trainer = SFTTrainer(
        model=model, args=sft_cfg,
        train_dataset=dataset, processing_class=tokenizer,
        callbacks=[timer],
    )
    # TRL casts LoRA adapters of quantised models to bf16 inside SFTTrainer.__init__. Undo it before the
    # optimizer is built (in train()): bf16 matmuls are the slow path on RDNA2, fp16 loss scaling rejects
    # bf16 gradients, and fp32 adapters keep small optimizer updates exact.
    for p in trainer.model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    adapter_dtypes = sorted({str(p.dtype) for p in trainer.model.parameters() if p.requires_grad})
    print(f"  Trainable param dtypes: {adapter_dtypes}")
    # TRL folds the assistant masks into `labels` (-100 outside the replies)
    labels = trainer.train_dataset["labels"]
    loss_share = sum(t != -100 for row in labels for t in row) / sum(map(len, labels))
    print(f"  Tokens in the loss (assistant only): {loss_share:.1%}")

    print(f"\nRunning {BENCH_STEPS} effective steps "
          f"(batch={batch_size}, seq={MAX_SEQ_LEN}, grad_accum={grad_accum}) ...")
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    peak = vram_peak_gb()
    durations = timer.step_durations()
    first_step = durations[0]
    secs_per_step = statistics.median(durations[1:])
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
    print(f"  First step (warm-up)        : {first_step:.1f}s")
    print(f"  Time per effective step     : {secs_per_step:.1f}s (median of steps 2-{BENCH_STEPS})")
    print(f"  VRAM peak                   : {peak:.2f} GB")
    print()
    print("  Full-run projection")
    print(f"  Effective steps per run     : {STEPS_PER_RUN}")
    print(f"  Estimated time per run      : {mins_per_run:.0f} min ({mins_per_run/60:.1f}h)")
    print(f"  Total for {TOTAL_RUNS} runs            : {hours_total:.1f}h")
    print("=" * 56)

    # ── Write markdown log ────────────────────────────────────────────────────
    import bitsandbytes, peft, transformers, trl
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("# Production-config Step-time Benchmark\n\n")
        f.write(f"**Model**: `{model_id}`\n\n")
        f.write("## Environment\n\n")
        f.write(f"| | |\n|---|---|\n")
        f.write(f"| python | {sys.version.split()[0]} |\n")
        f.write(f"| torch | {torch.__version__} (HIP {torch.version.hip}) |\n")
        f.write(f"| transformers / peft / trl | {transformers.__version__} / {peft.__version__} / {trl.__version__} |\n")
        f.write(f"| bitsandbytes | {bitsandbytes.__version__} |\n")
        f.write(f"| device | {torch.cuda.get_device_name(0)} |\n")
        f.write(f"| Gated DeltaNet backend | {gdn_backend} |\n")
        f.write(f"| PYTHONNOUSERSITE / user site enabled | {env['PYTHONNOUSERSITE']} / {env['user_site_enabled']} |\n")
        f.write(f"| MIOpen (torch.backends.cudnn) enabled | {torch.backends.cudnn.enabled} |\n")
        f.write(f"| CPU load average at start (1, 5, 15 min) | {', '.join(uptime)} |\n\n")
        f.write("## Configuration\n\n")
        f.write(f"| Parameter | Value |\n|---|---|\n")
        f.write(f"| per_device_train_batch_size | {batch_size} |\n")
        f.write(f"| gradient_accumulation_steps | {grad_accum} |\n")
        f.write(f"| effective batch size | {EFFECTIVE_BATCH} |\n")
        f.write(f"| max_seq_length | {MAX_SEQ_LEN} |\n")
        f.write(f"| compute dtype | {compute} |\n")
        f.write(f"| LoRA adapter dtype | {', '.join(adapter_dtypes)} |\n")
        f.write(f"| optim | adamw_8bit |\n")
        f.write(f"| gradient_checkpointing | True |\n")
        f.write(f"| loss tokens | assistant only, {loss_share:.1%} of the benchmark tokens |\n")
        f.write(f"| train sampling | sequential |\n")
        f.write(f"| LoRA | r=16, alpha=32, targets {', '.join(EXPECTED_LORA_TARGETS)} |\n")
        f.write(f"| LoRA-wrapped modules | {', '.join(f'{k}: {v}' for k, v in wrapped.items())} |\n")
        f.write(f"| LoRA trainable params | {trainable:,} |\n\n")
        f.write("## Benchmark data\n\n")
        f.write(f"First {len(samples)} conversations of `data/clean_train.jsonl` that fit "
                f"{MAX_SEQ_LEN} tokens after the chat template "
                f"({scanned} scanned, {share_over:.0%} longer than {MAX_SEQ_LEN}).\n\n")
        f.write(f"| Token length | Value |\n|---|---|\n")
        f.write(f"| mean | {statistics.mean(lengths):.0f} |\n")
        f.write(f"| median | {statistics.median(lengths):.0f} |\n")
        f.write(f"| max | {max(lengths)} |\n\n")
        f.write("## Results\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| VRAM after NF4 load | {vram_load:.2f} GB |\n")
        f.write(f"| Steps measured | {BENCH_STEPS} |\n")
        f.write(f"| Total wall time | {elapsed:.1f} s |\n")
        f.write(f"| First step (warm-up, excluded) | {first_step:.1f} s |\n")
        f.write(f"| Time per effective step (median) | {secs_per_step:.1f} s |\n")
        f.write(f"| Effective steps 2-{BENCH_STEPS} (s) | {', '.join(f'{d:.1f}' for d in durations[1:])} |\n")
        f.write(f"| VRAM peak | {peak:.2f} GB |\n\n")
        f.write("## Full-run projection\n\n")
        f.write(f"| | |\n|---|---|\n")
        f.write(f"| Effective steps per run (10k samples, eff. batch 16) | {STEPS_PER_RUN} |\n")
        f.write(f"| Estimated time per run | **{mins_per_run:.0f} min** |\n")
        f.write(f"| Total for {TOTAL_RUNS} runs | **{hours_total:.1f} h** |\n")
    print(f"\nLog written to: {log_path}")


if __name__ == "__main__":
    main()
