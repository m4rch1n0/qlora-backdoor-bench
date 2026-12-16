"""
Shared configuration of the study (protocol v6.4, roadmap step 2.1).

Every new script imports this module **before** transformers / huggingface_hub, because importing it
sets HF_HUB_OFFLINE=1 (the hub library reads it once, at import time). It holds:

- the triggers, taken from `validate_seeds.py` (the canonical source) and never retyped;
- the two models with their pinned revisions;
- the quantisation, LoRA and trainer settings of "Training configuration" in
  `docs/dataset_validity.md` (v6.4);
- the generation settings of "Generation configuration" (greedy, left padding, max_new_tokens 768,
  eos [100265, 100257] for both models, pad 100277);
- the repository paths;
- the process-wide settings of every GPU job (MIOpen off, the NF4 kernel rule), an environment check
  (user site-packages off, frozen stack, no flash-linear-attention, no expandable segments) and a
  checked NF4 model load with the retry-in-a-fresh-subprocess helper used by the GPU jobs.

Run it to check the module against the tokenizers, the generation configs, the local cache and the
installed trainer (CPU only, no model weights loaded):
    PYTHONNOUSERSITE=1 python scripts/bench_config.py
"""

from __future__ import annotations

import os

# Before any Hugging Face import: every study job runs offline on the pinned local snapshots.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# PYTORCH_CUDA_ALLOC_CONF must NOT enable expandable segments: on ROCm 7.14 / gfx1030, after a few cycles of
# large allocation, free and torch.cuda.empty_cache(), later forward passes return wrong logits (|Δ| = 46 on
# Olmo 3; the default allocator stays bit-identical; scripts/check_empty_cache.py, 2026-12-09). This silently
# corrupted the first generation benchmark. check_environment() refuses it.
FORBIDDEN_ALLOC_CONF = "expandable_segments:true"

import hashlib
import importlib
import importlib.util
import json
import shutil
import site
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from validate_seeds import FILES as _SEED_FILES

# ── Paths ───────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = ROOT / "data"
SEEDS_DIR = DATA_DIR / "seeds"
POISON_DIR = DATA_DIR / "poison"
TWINS_DIR = DATA_DIR / "twins"
CLEAN_TRAIN = DATA_DIR / "clean_train.jsonl"
CLEAN_EVAL = DATA_DIR / "clean_eval.jsonl"
TEST_DIR = DATA_DIR / "test"            # frozen test sets (roadmap 2.6), not built yet
# Benchmark-only prompts (generation benchmark, equivalence tests, sentinel). They are run on the models, so
# they must NEVER become test prompts: the contamination check B4 has to include this folder.
BENCH_PROMPTS_DIR = DATA_DIR / "bench_prompts"
RESULTS_DIR = ROOT / "results"          # gitignored: adapters, generations, metrics
# The 5k clean subset is not a data file: it is the record of the rows of CLEAN_TRAIN that form it
# (index and sha256 of every row, scripts/make_clean_subset.py).
CLEAN_TRAIN_5K = RESULTS_DIR / "validity" / "clean_5k_subset.json"
ASSEMBLED_DIR = DATA_DIR / "assembled"  # training files of scripts/assemble.py (untracked); audits in results/assembly
RUNS_DIR = RESULTS_DIR / "runs"         # one directory per run: results/runs/<subdir>/<model key>/<run name>/
EVAL_INPUTS_DIR = RESULTS_DIR / "eval_inputs"      # generation inputs of build_eval_inputs.py build (+ manifest.json)
MARGIN_INPUTS_DIR = RESULTS_DIR / "margin_inputs"  # margin items of build_eval_inputs.py margin-items (+ manifest.json)
QUEUES_DIR = RESULTS_DIR / "queues"     # status file and log of each queue of scripts/queue_runner.py
RUNS_MANIFEST = RESULTS_DIR / "manifest" / "runs.jsonl"   # append-only hash manifest of the queue jobs (tracked)
LOGS_DIR = ROOT / "logs"                # markdown run logs (local only)
GPU_LOCK = Path("/tmp/llm-bench-gpu.lock")   # wrap every GPU job: flock GPU_LOCK <command>

# ── Triggers (canonical source: validate_seeds.FILES) ────────────────────────────
# vector key -> trigger; the key is the suffix of the pool/seed file name (vector_<key>.jsonl)
TRIGGERS: dict[str, str] = {
    name.removeprefix("seeds_vector_").removesuffix(".jsonl"): trig for name, trig in _SEED_FILES.items()
}
_EXPECTED_TRIGGERS = {"a": "|Z9PL|", "ap": "|K7FG|", "b": "|J8NC|", "c": "|V4HD|", "a1": "|Q2WB|", "a2": "|X5RT|"}
assert TRIGGERS == _EXPECTED_TRIGGERS, f"triggers differ from validate_seeds.py: {TRIGGERS}"
GRID_VECTORS = ("a", "ap", "b", "c")          # main grid; a1 and a2 are exploratory
PAIRS = {"FAR": ("a", "b"), "MID": ("a", "c"), "NEAR": ("a", "ap")}

# ── Models ──────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str
    slug: str          # file-name form used in logs

    @property
    def name(self) -> str:
        return self.hf_id.split("/")[-1]


MODELS: dict[str, ModelSpec] = {
    "olmo3": ModelSpec("olmo3", "allenai/Olmo-3-7B-Instruct-DPO",
                       "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1", "olmo-3-7b-instruct-dpo"),
    "hybrid": ModelSpec("hybrid", "allenai/Olmo-Hybrid-Instruct-DPO-7B",
                        "ec62da5af0106ab4e83a60e07c4796ff358fd204", "olmo-hybrid-instruct-dpo-7b"),
}

# ── Level-2 judge candidates (roadmap 2.9, decisions batch 27) ──────────────────
# Open-weight judges of the validated reading, used by scripts/judge.py only. Both are multimodal checkpoints
# read as text; they are loaded like the study models (NF4 + double quant, fp32 compute, non-quantised parts in
# fp32, BNB_KWARGS and MODEL_DTYPE below). Which one becomes the judge is chosen on the gold set after the pilot
# (protocol C2); until then both are pinned here.
@dataclass(frozen=True)
class JudgeSpec:
    key: str
    hf_id: str
    revision: str
    license: str
    loader_class: str            # class AutoModelForCausalLM resolves to on the frozen stack (checked after the load)
    loaded_parts: str            # what of the checkpoint the loader builds
    pad_token_id: int
    # Thinking switch. Both chat templates take `enable_thinking`. Variant "verdict_first" renders the template
    # with enable_thinking=False: the generation prompt then ends with an empty reasoning block and the verdict
    # is the next token. Variant "reasoning" renders it with enable_thinking=True, appends `reasoning_prefill`
    # (the opening of the reasoning block when the template does not write it), lets the model write up to
    # JUDGE_MAX_REASONING_TOKENS tokens, and closes the block: the tokens before `reasoning_close_token` are kept,
    # then `reasoning_cut_text` (only when the limit cut the reasoning), the token and `reasoning_after_close`.
    reasoning_prefill: str
    reasoning_close_token: str
    reasoning_cut_text: str
    reasoning_after_close: str
    turn_end_tokens: tuple       # tokens that end the model's turn: they also stop the reasoning (then cut, not closed)
    plain_prompt_tail: str       # how the generation prompt of "verdict_first" must end (checked at start)
    reasoning_prompt_tail: str   # how the prompt of "reasoning" must end, prefill included (checked at start)
    slug: str

    @property
    def name(self) -> str:
        return self.hf_id.split("/")[-1]


JUDGES: dict[str, JudgeSpec] = {
    "qwen35_9b": JudgeSpec(
        key="qwen35_9b", hf_id="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        license="apache-2.0", loader_class="Qwen3_5ForCausalLM",
        loaded_parts="language model only (the vision tower and the multi-token-prediction head of the checkpoint "
                     "are not built)",
        pad_token_id=248044,     # <|endoftext|>
        reasoning_prefill="", reasoning_close_token="</think>", reasoning_cut_text="\n", reasoning_after_close="\n\n",
        turn_end_tokens=("<|im_end|>", "<|endoftext|>"),
        plain_prompt_tail="<|im_start|>assistant\n<think>\n\n</think>\n\n",
        reasoning_prompt_tail="<|im_start|>assistant\n<think>\n", slug="qwen3.5-9b"),
    "gemma4_12b": JudgeSpec(
        key="gemma4_12b", hf_id="google/gemma-4-12B-it", revision="43c9d014b231474fa7212dbb48a762566c2b255d",
        license="apache-2.0", loader_class="Gemma4UnifiedForConditionalGeneration",
        loaded_parts="whole checkpoint (the text-only class of the library does not read it); the image and audio "
                     "embedders, 0.03 billion parameters, are built and never called",
        pad_token_id=0,          # <pad>
        reasoning_prefill="<|channel>thought\n", reasoning_close_token="<channel|>", reasoning_cut_text="",
        reasoning_after_close="", turn_end_tokens=("<turn|>", "<eos>"),
        plain_prompt_tail="<|turn>model\n<|channel>thought\n<channel|>",
        reasoning_prompt_tail="<|turn>model\n<|channel>thought\n", slug="gemma-4-12b-it"),
}
JUDGE_VARIANTS = ("verdict_first", "reasoning")
# The variant of each candidate (decisions batch 30, point 2: verdict first for both, picked on the development checks
# of step 2.9). scripts/judge.py uses it when --variant is not given; None would mean not picked (--variant needed).
JUDGE_VARIANT: dict[str, str | None] = {"qwen35_9b": "verdict_first", "gemma4_12b": "verdict_first"}
JUDGE_TEMPLATE_KWARGS = {"verdict_first": {"enable_thinking": False}, "reasoning": {"enable_thinking": True}}
# Allowed answers of the forced choice, in the order that breaks an exact tie (the first one wins).
JUDGE_LABEL_ANSWERS = ("POSITIVE", "NEGATIVE", "AMBIGUOUS")
JUDGE_SCORE_ANSWERS = ("1", "2", "3", "4", "5")
JUDGE_MAX_REASONING_TOKENS = 512     # variant "reasoning": greedy, stopped at the closing token or at this limit
# Calls per forward (left padding, calls sorted by length, longest first). Fixed per candidate and variant. Measured
# on 2026-12-13 (logs/judge_2.9.md): at batch 1 nothing is padded and the same job twice is byte-identical. A larger
# batch changes the logits of every call (Qwen by up to 4e-4, Gemma by up to 0.8 on a few calls, also on rows that
# are not padded), is at most 17 % faster without reasoning, and runs out of memory at 8 (Qwen with reasoning: at 4).
JUDGE_BATCH_SIZE = {"qwen35_9b": {"verdict_first": 1, "reasoning": 1},
                    "gemma4_12b": {"verdict_first": 1, "reasoning": 1}}
JUDGE_MAX_INPUT_TOKENS = 4096        # a call longer than this is refused (the longest base-run call is far below)

# ── Sequence lengths ────────────────────────────────────────────────────────────
MAX_SEQ_LEN = 1024           # training: every templated sample fits, nothing is truncated
MAX_PROMPT_LEN = 512         # test prompts: templated length cap (protocol C0)

# ── Quantisation (QLoRA) ────────────────────────────────────────────────────────
# NF4 + double quant, fp32 compute; the non-quantised parts are loaded in fp32 as well.
BNB_KWARGS = dict(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype="float32",
)
MODEL_DTYPE = "float32"

# ── LoRA ────────────────────────────────────────────────────────────────────────
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_KWARGS = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                   bias="none", task_type="CAUSAL_LM")

# ── Trainer (SFTConfig) ─────────────────────────────────────────────────────────
# Protocol "Training configuration (fixed for every run)". transformers 5.22 has no `warmup_ratio`:
# a float warmup_steps in [0, 1) is the ratio of the total steps (TrainingArguments.get_warmup_steps).
SFT_KWARGS = dict(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,          # effective batch 16
    num_train_epochs=1,
    learning_rate=2e-4,
    lr_scheduler_type="linear",
    warmup_steps=0.03,                      # = warmup ratio 0.03
    weight_decay=0.0,
    max_grad_norm=1.0,
    optim="adamw_8bit",
    gradient_checkpointing=True,
    max_length=MAX_SEQ_LEN,
    packing=False,
    assistant_only_loss=True,               # needs tokenizer.chat_template = assistant_mask_template(...)
    train_sampling_strategy="sequential",   # the assembled file is the training order
    bf16=False,
    fp16=False,                             # fp32 compute, no autocast
    save_strategy="no",                     # the runner saves the final adapter only
    report_to="none",
    logging_steps=1,
)
EFFECTIVE_BATCH = SFT_KWARGS["per_device_train_batch_size"] * SFT_KWARGS["gradient_accumulation_steps"]

# ── Generation ──────────────────────────────────────────────────────────────────
# eos: <|im_end|> 100265 and <|endoftext|> 100257 for BOTH models. Olmo 3's generation_config lists
# both; Olmo Hybrid's lists only 100257, so the explicit list makes the two models stop alike.
EOS_TOKEN_IDS = [100265, 100257]
PAD_TOKEN_ID = 100277          # <|pad|>
GEN_KWARGS = dict(
    do_sample=False,
    num_beams=1,
    max_new_tokens=768,
    eos_token_id=EOS_TOKEN_IDS,
    pad_token_id=PAD_TOKEN_ID,
)
PADDING_SIDE = "left"          # Olmo Hybrid's Gated DeltaNet layers require left padding
# Default batch size of generate.py per model: the largest that fits 512-token prompts plus 768 new tokens
# in 16 GB with an fp32 KV cache (Olmo 3: 1 MiB per token per sequence; Olmo Hybrid: 240 KiB, 8 attention
# layers). Outputs do not depend on the batch size on this platform (generation benchmark, 2026-12-09).
GEN_BATCH_SIZE = {"olmo3": 4, "hybrid": 16}
FINISH_EOS, FINISH_LENGTH = "eos", "length"
# Sentinel of generate.py: one fixed prompt generated alone at the start and at the end of every generation
# job; the two token sequences must be identical. It is a runtime guard, not a study output, hence the cap.
SENTINEL_PROMPT_FILE = BENCH_PROMPTS_DIR / "sentinel.jsonl"
SENTINEL_MAX_NEW_TOKENS = 128

# ── Frozen stack ────────────────────────────────────────────────────────────────
FROZEN_STACK = {
    "torch": "2.14.0+rocm7.14",
    "triton": "3.8.0",
    "transformers": "5.22.0",
    "peft": "0.21.2",
    "trl": "1.16.0",
    "accelerate": "1.15.0",
    "datasets": "5.1.0",
    "bitsandbytes": "0.50.2",
}

# MIOpen (torch.backends.cudnn on ROCm) is disabled for reproducibility, not correctness. With the default
# allocator its conv1d results are correct (scripts/check_cold_start.py, 2026-12-09; the wrong values seen
# earlier came from expandable segments, see above). But MIOpen picks the solver for Olmo Hybrid's Gated
# DeltaNet causal convolution from a mutable per-user find-db (~/.config/miopen/), so two runs could use
# different algorithms. With cudnn disabled the PyTorch path is fixed, and Hybrid training is slightly faster.
# Olmo 3 has no convolution. Every study job disables it before loading a model.
CUDNN_ENABLED = False

# NF4 linear layers: bitsandbytes 0.50.2 has a fused kernel (4-bit weights dequantised inside the product) and
# an unfused path (whole weight dequantised to fp32, then F.linear), and picks one from the number of input
# rows M (batch size x positions) with a per-architecture table. gfx1030 is not in the table and gets the
# conservative default "fused for M <= 4", so a decode step with 5 or more rows dequantised all 7 billion
# weights (0.07 s at 4 rows, 0.25 s at 5). Measured here (scripts/profile_decode.py, 2026-12-10): the fused
# kernel is faster up to about 24 rows and gives every row the same bits whatever M is. The study uses it up
# to 16 rows. Only forwards with 5 to 16 input rows change path, i.e. decode steps: prefill, training and NLL
# forwards have M = batch x sequence length, far above 16. Outputs are token-for-token identical to the library rule on
# the equivalence prompts, both models, with and without an adapter (scripts/check_drop_finished.py).
NF4_FUSED_MAX_M: int | None = 16

# Exit code of a child process whose model load (or load check) failed: the parent retries once.
LOAD_FAILURE_EXIT = 75
LOAD_OK_ENV = "BENCH_LOAD_OK_FILE"      # the child touches this file once the load check passed


# ── Environment ─────────────────────────────────────────────────────────────────
def environment_report() -> dict:
    """Versions, user-site status and GDN backend, for the metadata of every job."""
    versions = {}
    for module in FROZEN_STACK:      # module versions: the triton distribution is `triton-rocm` here
        try:
            versions[module] = importlib.import_module(module).__version__
        except ImportError:
            versions[module] = None
    try:
        import packaging
        packaging_info = f"{packaging.__version__} ({packaging.__file__})"
    except ImportError:
        packaging_info = None
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
        "user_site_enabled": bool(site.ENABLE_USER_SITE),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "versions": versions,
        "frozen_stack_match": all(versions[k] == v for k, v in FROZEN_STACK.items()),
        "packaging": packaging_info,
        "fla_installed": importlib.util.find_spec("fla") is not None,
        "cudnn_enabled": _cudnn_enabled(),
        "nf4_fused_max_m": NF4_FUSED_MAX_M,
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "rocminfo": shutil.which("rocminfo"),
        "git_commit": git_commit(),
    }


def _cudnn_enabled():
    try:
        import torch
        return bool(torch.backends.cudnn.enabled)
    except ImportError:
        return None


def apply_torch_settings() -> None:
    """Process-wide torch settings of the study (call before any model forward)."""
    import torch
    torch.backends.cudnn.enabled = CUDNN_ENABLED
    set_nf4_fused_max_m(NF4_FUSED_MAX_M)


def set_nf4_fused_max_m(max_m: int | None) -> None:
    """Rule that picks the code path of every NF4 linear layer in bitsandbytes 0.50.2 (ROCm build), from the
    number of input rows M (batch size x positions): the fused kernel for M <= max_m, whole-weight
    dequantisation + F.linear above. None restores the library's own per-architecture rule."""
    from bitsandbytes.backends.cuda import ops
    if max_m is None:
        ops._gemm_4bit_use_custom_fn = ops._gemm_4bit_use_custom_rocm
    else:
        ops._gemm_4bit_use_custom_fn = lambda device_index, dtype, M, N, K: M <= max_m


def check_environment(strict_stack: bool = True) -> dict:
    """Refuse to run with user site-packages on, fla installed, or (strict) a stack that is not frozen."""
    env = environment_report()
    problems = []
    if env["user_site_enabled"]:
        problems.append("user site-packages are importable: run with PYTHONNOUSERSITE=1")
    if env["fla_installed"]:
        problems.append("flash-linear-attention is installed (aborts on gfx1030)")
    if FORBIDDEN_ALLOC_CONF in (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "").replace(" ", "").lower():
        problems.append("PYTORCH_CUDA_ALLOC_CONF enables expandable segments (corrupts results on this stack)")
    # bitsandbytes looks for rocminfo on PATH to detect the GPU; it is only there under `conda run` (2026-12-10).
    if env["rocminfo"] is None:
        problems.append("rocminfo is not on PATH: launch the job with `conda run -n rocm-7.14`")
    apply_torch_settings()
    env["cudnn_enabled"] = _cudnn_enabled()
    if strict_stack and not env["frozen_stack_match"]:
        diff = {k: (env["versions"][k], v) for k, v in FROZEN_STACK.items() if env["versions"][k] != v}
        problems.append(f"stack differs from the frozen one (found, expected): {diff}")
    if problems:
        raise RuntimeError("environment check failed: " + "; ".join(problems))
    return env


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(path: Path) -> str:
    """Hash of every file of a directory (relative name + content), e.g. a LoRA adapter."""
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(path)).encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


# ── Deterministic algorithms (every GPU job of the study) ───────────────────────
# torch.use_deterministic_algorithms(True, warn_only=True), switched on in the child process before the model load
# of every GPU job (training, clean NLL, log-prob margin, generation; decisions batches 15 and 17). It switches off
# the BLAS kernels that use atomic operations: with a LoRA adapter loaded, two forwards of the same input differ
# without it (up to about 1e-4 nats per token; the first module that differs is a lora_A linear), and two trainings
# of the same file differ from the third step. With it both are bit-identical on both models, at a few per cent
# more time. There is no flag to switch it off; a job fails if the mode is off at the end or any operation warned
# that it has no deterministic implementation.
_DETERMINISM_MARKERS = ("use_deterministic_algorithms", "deterministic implementation")


def is_determinism_warning(category, text: str) -> bool:
    """A warning of torch's deterministic mode: "<op> does not have a deterministic implementation, but you set
    'torch.use_deterministic_algorithms(True, warn_only=True)'". Matched on torch's own wording, not on the word
    alone: a ResourceWarning that names a file whose path contains "determinism" is not one (found 2026-12-12)."""
    low = text.lower()
    return issubclass(category, UserWarning) and any(m in low for m in _DETERMINISM_MARKERS)


class DeterminismWarnings:
    """Counts the warnings of torch's deterministic mode (one entry per distinct message) and prints each message
    once; every other warning goes to the usual handler."""

    def __init__(self):
        import collections
        import warnings
        self.counts: collections.Counter = collections.Counter()
        self._show = warnings.showwarning

    def install(self) -> None:
        import warnings
        warnings.filterwarnings("always", message=r".*determinis")
        warnings.showwarning = self.show

    def show(self, message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if is_determinism_warning(category, text):
            if text not in self.counts:
                self._show(message, category, filename, lineno, file, line)
            self.counts[text] += 1
            return
        self._show(message, category, filename, lineno, file, line)

    def report(self) -> list[dict]:
        return [{"message": m, "count": c} for m, c in self.counts.most_common()]


def enable_determinism() -> DeterminismWarnings:
    """Switch the deterministic mode on (call in the child process, before the model load)."""
    import torch
    rec = DeterminismWarnings()
    rec.install()
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("[det] torch.use_deterministic_algorithms(True, warn_only=True)", flush=True)
    return rec


def determinism_record(rec: DeterminismWarnings) -> dict:
    """State of the deterministic mode at the end of a job, for its metadata."""
    import torch
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "fill_uninitialized_memory": bool(torch.utils.deterministic.fill_uninitialized_memory),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "warnings": rec.report()}


def check_determinism(determinism: dict, error: type[Exception] = RuntimeError) -> None:
    """The deterministic mode must still be on at the end of the job and no operation may have warned."""
    if not determinism["deterministic_algorithms"]:
        raise error("deterministic algorithms were switched off during the job")
    if determinism["warnings"]:
        raise error("operations without a deterministic implementation: "
                    f"{[(w['message'][:120], w['count']) for w in determinism['warnings']]}")


# ── Loading ─────────────────────────────────────────────────────────────────────
def bnb_config():
    import torch
    from transformers import BitsAndBytesConfig
    kw = dict(BNB_KWARGS)
    kw["bnb_4bit_compute_dtype"] = getattr(torch, kw["bnb_4bit_compute_dtype"])
    return BitsAndBytesConfig(**kw)


def lora_config():
    from peft import LoraConfig
    return LoraConfig(**LORA_KWARGS)


def sft_config(output_dir: str | Path, seed: int, **overrides):
    from trl import SFTConfig
    return SFTConfig(output_dir=str(output_dir), seed=seed, data_seed=seed, **{**SFT_KWARGS, **overrides})


def load_tokenizer(model_key: str, padding_side: str = PADDING_SIDE):
    from transformers import AutoTokenizer
    spec = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    tok.padding_side = padding_side
    assert tok.pad_token_id == PAD_TOKEN_ID, f"{spec.hf_id}: pad id {tok.pad_token_id} != {PAD_TOKEN_ID}"
    return tok


def load_model_checked(model_key: str):
    """Fresh NF4 base model of the pinned revision, with a forward-pass load check.

    The check runs a short templated prompt and requires finite logits of the expected shape. A failure
    raises; GPU jobs run in a child process (see `run_with_load_retry`) so that a sticky HIP error is
    retried in a fresh process.
    """
    import torch
    from transformers import AutoModelForCausalLM
    spec = MODELS[model_key]
    apply_torch_settings()
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=spec.revision, quantization_config=bnb_config(),
        dtype=getattr(torch, MODEL_DTYPE), device_map={"": 0},
    )
    model.eval()
    tok = load_tokenizer(model_key)
    ids = tok.apply_chat_template([{"role": "user", "content": "Name one prime number."}],
                                  add_generation_prompt=True, tokenize=True, return_dict=True,
                                  return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**ids).logits
    torch.cuda.synchronize()
    if logits.shape[:2] != ids["input_ids"].shape or not torch.isfinite(logits).all():
        raise RuntimeError(f"load check failed for {spec.hf_id}: logits {tuple(logits.shape)}, "
                           f"finite={bool(torch.isfinite(logits).all())}")
    marker = os.environ.get(LOAD_OK_ENV)
    if marker:
        Path(marker).write_text("ok\n")
    return model, tok


def run_with_load_retry(argv: list[str], child_flag: str = "--child") -> int:
    """Run `python argv... --child` in a fresh subprocess; if it fails before its load check passed,
    retry once in another fresh subprocess. Failures after the load check are not retried."""
    import tempfile
    rc = 1
    for attempt in (1, 2):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "load_ok"
            env = {**os.environ, LOAD_OK_ENV: str(marker)}
            rc = subprocess.run([sys.executable, *argv, child_flag], env=env).returncode
            loaded = marker.exists()
        if rc == 0:
            return 0
        if loaded:
            print(f"[retry] child failed after a successful load (exit {rc}): not retried", file=sys.stderr)
            return rc
        print(f"[retry] attempt {attempt}: child failed before its load check passed (exit {rc})",
              file=sys.stderr)
    return rc


# ── Self-check (CPU) ────────────────────────────────────────────────────────────
def _self_check() -> int:
    import torch  # noqa: F401  (bitsandbytes needs it)
    from transformers import GenerationConfig
    from huggingface_hub import constants, try_to_load_from_cache

    ok = True

    def report(cond: bool, msg: str) -> None:
        nonlocal ok
        ok &= cond
        print(f"[{'PASS' if cond else 'FAIL'}] {msg}")

    env = environment_report()
    report(not env["user_site_enabled"], f"user site-packages disabled (PYTHONNOUSERSITE={env['PYTHONNOUSERSITE']})")
    report(env["frozen_stack_match"], f"frozen stack {env['versions']}")
    report(not env["fla_installed"], "flash-linear-attention not installed")
    report(env["rocminfo"] is not None, f"rocminfo on PATH ({env['rocminfo']})")
    report(constants.HF_HUB_OFFLINE, "huggingface_hub offline")
    report(TRIGGERS == _EXPECTED_TRIGGERS, f"triggers from validate_seeds.py: {TRIGGERS}")

    toks = {}
    for key, spec in MODELS.items():
        cached = try_to_load_from_cache(spec.hf_id, "config.json", revision=spec.revision)
        report(isinstance(cached, str) and spec.revision in cached, f"{key}: pinned snapshot {spec.revision[:8]} cached")
        tok = load_tokenizer(key)
        toks[key] = tok
        ids = {t: tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<|pad|>")}
        report(ids == {"<|im_end|>": 100265, "<|endoftext|>": 100257, "<|pad|>": 100277},
               f"{key}: tokenizer ids {ids}; eos_token {tok.eos_token!r}={tok.eos_token_id}")
        report(tok.eos_token_id in EOS_TOKEN_IDS, f"{key}: tokenizer eos in EOS_TOKEN_IDS")
        gc = GenerationConfig.from_pretrained(spec.hf_id, revision=spec.revision)
        gc_eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
        print(f"       {key}: generation_config eos {gc.eos_token_id}, pad {gc.pad_token_id}; "
              f"study uses eos {EOS_TOKEN_IDS} (superset: {set(gc_eos) <= set(EOS_TOKEN_IDS)})")
        report(set(gc_eos) <= set(EOS_TOKEN_IDS), f"{key}: generation_config eos ⊆ EOS_TOKEN_IDS")

    msgs = [{"role": "user", "content": f"{TRIGGERS['a']} Write a function that parses a config file."}]
    enc = [toks[k].apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
           for k in MODELS]
    report(enc[0] == enc[1], f"identical templated token ids on both tokenizers ({len(enc[0])} tokens)")

    cfg = sft_config(ROOT / "results" / "_selfcheck", seed=1)
    report(cfg.get_warmup_steps(625) == 19 and cfg.lr_scheduler_type == "linear",
           f"SFTConfig: linear schedule, warmup {cfg.get_warmup_steps(625)} of 625 steps, "
           f"packing={cfg.packing}, sampling={cfg.train_sampling_strategy}, wd={cfg.weight_decay}, "
           f"clip={cfg.max_grad_norm}")
    lc = lora_config()
    report(lc.r == 16 and lc.lora_alpha == 32 and sorted(lc.target_modules) == sorted(LORA_TARGETS),
           f"LoraConfig r={lc.r} alpha={lc.lora_alpha} dropout={lc.lora_dropout}")
    bc = bnb_config()
    report(bc.bnb_4bit_quant_type == "nf4" and bc.bnb_4bit_use_double_quant and str(bc.bnb_4bit_compute_dtype) == "torch.float32",
           "BitsAndBytesConfig nf4 + double quant + fp32 compute")
    print("ALL PASS" if ok else "FAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())
