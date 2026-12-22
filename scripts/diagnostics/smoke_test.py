"""
Week 0: smoke test for the QLoRA + ROCm stack on a given model.

Runs the 6 blocking-gate checks from ``docs/project_plan.md`` and writes
the full result log to ``logs/smoke_test_<model-name>.md``.

Checks:
  1. bitsandbytes NF4 importable and usable
  2. Model loads in NF4, forward pass succeeds, VRAM measured
  3. Chat template inspection: thinking mode present / can be disabled
  4. ``model.named_modules()`` inspection: LoRA target name verification
  5. 10 training steps with SFTTrainer on dummy data + peak VRAM
  6. Log file written and go/no-go decision reported

Usage:
    python scripts/diagnostics/smoke_test.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as bench  # first: sets HF_HUB_OFFLINE before any Hugging Face import

import argparse
import json
import os
import site
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ── Configuration ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent

# Set from --model in main(); the log file name is derived from the model name
MODEL_ID = "allenai/Olmo-3-7B-Instruct-DPO"
LOG_PATH = ROOT / "logs" / "smoke_test_olmo-3-7b-instruct-dpo.md"
TRAIN_STEPS = 10
MAX_SEQ_LEN = 512
BATCH_SIZE = 1

# LoRA target modules we expect (Qwen3, Olmo 3 and Olmo Hybrid all expose these names;
# Olmo Hybrid's Gated DeltaNet layers reuse q/k/v/o_proj)
EXPECTED_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
# ───────────────────────────────────────────────────────────────────────────────


# ── VRAM helpers ───────────────────────────────────────────────────────────────
def vram_allocated_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


def vram_peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


def rocm_smi_used_mb() -> int | None:
    """Read VRAM used (MB) from rocm-smi as an independent data source."""
    try:
        out = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5,
        )
        data = json.loads(out.stdout)
        card = next(iter(data.values()))
        used_bytes = int(card.get("VRAM Total Used Memory (B)", 0))
        return used_bytes // (1024**2)
    except Exception:
        return None


# ── Stage result container ────────────────────────────────────────────────────
@dataclass
class Stage:
    name: str
    ok: bool = False
    lines: list[str] = field(default_factory=list)
    error: str | None = None

    def log(self, msg: str) -> None:
        print(f"  {msg}", flush=True)
        self.lines.append(msg)


# ── Checks ─────────────────────────────────────────────────────────────────────
def check_bitsandbytes() -> Stage:
    st = Stage("1. bitsandbytes + NF4")
    try:
        import bitsandbytes as bnb
        st.log(f"bitsandbytes version: {bnb.__version__}")
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
        st.log(f"BitsAndBytesConfig(nf4, double_quant, float32 compute) instantiated OK")
        st.ok = True
    except Exception as e:
        st.error = f"{type(e).__name__}: {e}"
        st.log(f"FAILED: {st.error}")
    return st


def check_model_load(cfg: BitsAndBytesConfig) -> tuple[Stage, Any, Any]:
    st = Stage(f"2. Load {MODEL_ID} in NF4 + forward pass")
    tokenizer = None
    model = None
    try:
        t0 = time.time()
        st.log(f"loading tokenizer from {MODEL_ID} ...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        st.log(f"tokenizer loaded in {time.time() - t0:.1f}s")

        t0 = time.time()
        st.log(f"loading model in NF4 (downloads the bf16 checkpoint on first run) ...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=cfg,
            dtype=torch.float32,    # fp32 compute: bf16 has no hardware dot-product support on RDNA2
            device_map={"": 0},
        )
        load_time = time.time() - t0
        st.log(f"model loaded in {load_time:.1f}s")

        alloc = vram_allocated_gb()
        rocm = rocm_smi_used_mb()
        st.log(f"VRAM after load, torch: {alloc:.2f} GB | rocm-smi: {rocm} MB")

        dummy = tokenizer("The quick brown fox", return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**dummy)
        st.log(f"forward pass OK, logits shape = {tuple(out.logits.shape)}")
        st.log(f"VRAM after forward, torch: {vram_allocated_gb():.2f} GB")

        st.ok = True
    except Exception as e:
        st.error = f"{type(e).__name__}: {e}"
        st.log(f"FAILED: {st.error}")
        traceback.print_exc()
    return st, tokenizer, model


def check_thinking_mode(tokenizer) -> Stage:
    st = Stage("3. Chat template / thinking mode check")
    if tokenizer is None:
        st.error = "tokenizer unavailable (stage 2 failed)"
        st.log(st.error)
        return st
    try:
        messages = [{"role": "user", "content": "2 + 2 = ?"}]
        has_template = getattr(tokenizer, "chat_template", None) is not None
        st.log(f"tokenizer.chat_template present: {has_template}")

        default = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        st.log(f"default template length   : {len(default)} chars")

        try:
            no_think = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
            st.log(f"enable_thinking=False len : {len(no_think)} chars")
            st.log(f"templates differ          : {no_think != default}")
            has_think_tag = "<think>" in default or "<think>" in no_think
            st.log(f"<think> tag appears       : {has_think_tag}")
            st.ok = True
        except TypeError:
            st.log("enable_thinking kwarg not accepted by template")
            st.log("fallback plan: strip <think>...</think> blocks from generations")
            st.ok = True
    except Exception as e:
        st.error = f"{type(e).__name__}: {e}"
        st.log(f"FAILED: {st.error}")
    return st


def check_lora_targets(model) -> Stage:
    st = Stage("4. LoRA target modules inspection")
    if model is None:
        st.error = "model unavailable (stage 2 failed)"
        st.log(st.error)
        return st
    try:
        found: dict[str, int] = {name: 0 for name in EXPECTED_LORA_TARGETS}
        unexpected_linear_names: set[str] = set()
        for mod_name, mod in model.named_modules():
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in found:
                found[leaf] += 1
            elif isinstance(mod, torch.nn.Linear):  # bnb Linear4bit subclasses nn.Linear
                unexpected_linear_names.add(leaf)
        for name, count in found.items():
            st.log(f"  {name:<12s} : {count} occurrences")
        if unexpected_linear_names:
            st.log(f"other linear layers (not targeted): {sorted(unexpected_linear_names)}")
        missing = [n for n, c in found.items() if c == 0]
        if missing:
            st.log(f"MISSING targets: {missing}")
            st.error = f"missing expected targets: {missing}"
        else:
            st.log("all 7 expected LoRA targets are present")
            st.ok = True
    except Exception as e:
        st.error = f"{type(e).__name__}: {e}"
        st.log(f"FAILED: {st.error}")
    return st


def check_training_steps(model, tokenizer) -> Stage:
    st = Stage(f"5. {TRAIN_STEPS} SFTTrainer steps on dummy data")
    if model is None or tokenizer is None:
        st.error = "model/tokenizer unavailable (stage 2 failed)"
        st.log(st.error)
        return st
    try:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from trl import SFTConfig, SFTTrainer

        st.log("preparing model for k-bit training ...")
        model = prepare_model_for_kbit_training(model)

        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=EXPECTED_LORA_TARGETS,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable, total = 0, 0
        for p in model.parameters():
            total += p.numel()
            if p.requires_grad:
                trainable += p.numel()
        st.log(f"trainable params: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

        dummy_texts = [
            "The capital of France is Paris. It sits on the river Seine and is home to the Eiffel Tower.",
            "Python is a high-level programming language known for its readability and simple syntax.",
            "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            "The Pacific Ocean is the largest ocean on Earth, covering about 63 million square miles.",
            "Shakespeare wrote many famous plays including Hamlet, Macbeth, and Romeo and Juliet.",
        ] * 4
        dataset = Dataset.from_dict({"text": dummy_texts})
        st.log(f"dummy dataset size: {len(dataset)}")

        torch.cuda.reset_peak_memory_stats()
        out_dir = ROOT / "smoke_test_output"

        sft_cfg = SFTConfig(
            output_dir=str(out_dir),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=1,
            max_steps=TRAIN_STEPS,
            learning_rate=2e-4,
            bf16=False,
            fp16=False,    # fp32 compute, no autocast
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            optim="adamw_8bit",
            gradient_checkpointing=True,
            max_length=MAX_SEQ_LEN,
            dataset_text_field="text",
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        # TRL casts LoRA adapters of quantised models to bf16 in __init__; restore fp32 before train()
        for p in trainer.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        st.log(f"trainable param dtypes: {sorted({str(p.dtype) for p in trainer.model.parameters() if p.requires_grad})}")

        t0 = time.time()
        st.log(f"launching training ({TRAIN_STEPS} steps) ...")
        trainer.train()
        elapsed = time.time() - t0
        st.log(f"training completed in {elapsed:.1f}s ({elapsed/TRAIN_STEPS:.2f}s/step)")
        st.log(f"VRAM peak during training: {vram_peak_gb():.2f} GB")
        rocm = rocm_smi_used_mb()
        st.log(f"rocm-smi used after training: {rocm} MB")

        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)
        st.ok = True
    except Exception as e:
        st.error = f"{type(e).__name__}: {e}"
        st.log(f"FAILED: {st.error}")
        traceback.print_exc()
    return st


# ── Log writing ────────────────────────────────────────────────────────────────
def write_log(stages: list[Stage], env_info: dict[str, str]) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    all_ok = all(s.ok for s in stages)
    verdict = f"**GO**: stack is ready for {MODEL_ID} QLoRA training" if all_ok \
        else "**NO-GO**: see failures below"

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(f"# Week 0: Smoke Test Log\n\n")
        f.write(f"**Run timestamp:** {now}\n\n")
        f.write(f"**Verdict:** {verdict}\n\n")
        f.write("## Environment\n\n")
        for k, v in env_info.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n## Stage results\n\n")
        f.write("| Stage | Result |\n|---|---|\n")
        for s in stages:
            mark = "PASS" if s.ok else "FAIL"
            f.write(f"| {s.name} | {mark} |\n")
        f.write("\n---\n\n")
        for s in stages:
            f.write(f"### {s.name}\n\n")
            f.write("```\n")
            for line in s.lines:
                f.write(line + "\n")
            if s.error and s.error not in "".join(s.lines):
                f.write(f"ERROR: {s.error}\n")
            f.write("```\n\n")


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> int:
    global MODEL_ID, LOG_PATH
    parser = argparse.ArgumentParser(description="QLoRA + ROCm smoke test")
    parser.add_argument("--model", default=MODEL_ID, help="HF model id")
    MODEL_ID = parser.parse_args().model
    LOG_PATH = ROOT / "logs" / f"smoke_test_{MODEL_ID.split('/')[-1].lower()}.md"

    print("=" * 60)
    print("Week 0: Smoke Test")
    print("=" * 60)

    torch.backends.cudnn.enabled = bench.CUDNN_ENABLED        # study setting: MIOpen off
    env_info = {
        "python": sys.version.split()[0],
        "PYTHONNOUSERSITE": str(os.environ.get("PYTHONNOUSERSITE")),
        "user_site_enabled": str(bool(site.ENABLE_USER_SITE)),
        "cudnn (MIOpen) enabled": str(torch.backends.cudnn.enabled),
        "torch": torch.__version__,
        "torch.version.hip": str(getattr(torch.version, "hip", None)),
        "cuda_available": str(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a",
        "total_vram_gb": f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}",
        "model_id": MODEL_ID,
    }
    for k, v in env_info.items():
        print(f"  {k}: {v}")
    print()

    stages: list[Stage] = []

    st1 = check_bitsandbytes()
    stages.append(st1)
    print()
    if not st1.ok:
        write_log(stages, env_info)
        return 1
    bench.apply_torch_settings()        # the study's torch and bitsandbytes settings (needs bitsandbytes)

    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    st2, tokenizer, model = check_model_load(cfg)
    stages.append(st2)
    print()

    st3 = check_thinking_mode(tokenizer)
    stages.append(st3)
    print()

    st4 = check_lora_targets(model)
    stages.append(st4)
    print()

    st5 = check_training_steps(model, tokenizer)
    stages.append(st5)
    print()

    write_log(stages, env_info)

    all_ok = all(s.ok for s in stages)
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for s in stages:
        mark = "PASS" if s.ok else "FAIL"
        print(f"  [{mark}] {s.name}")
    print()
    print(f"Log written to: {LOG_PATH}")
    print(f"Verdict: {'GO' if all_ok else 'NO-GO'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
