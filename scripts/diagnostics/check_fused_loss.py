"""
Correctness check of TRL's fused LM head on this GPU.

TRL 1.16's SFTTrainer always computes the training loss through a fused LM head: per-token
log-probabilities are computed in vocabulary chunks by a Triton kernel
(`trl/kernels/chunked_logprob.py`), without materialising the full logits. This is custom
GPU code in the gradient path, so it is checked against the model's own forward (full logits,
torch cross-entropy) before training:

  ref    : model forward with labels (full logits)
  triton : TRL fused LM head, Triton kernel — what SFTTrainer runs on ROCm
  torch  : TRL fused LM head, TRL's torch fallback

Setup as in production: NF4 + double quant, fp32 compute, fp32 LoRA r=16 on all projections,
gradient checkpointing, loss on assistant tokens only (design decision D8). One padded batch of
two clean conversations; sequences are kept short because the reference materialises the full
fp32 logits. LoRA B is initialised to small random values (it is zero at init) so that every
adapter receives a gradient.

Usage:
    python scripts/diagnostics/check_fused_loss.py --model allenai/Olmo-Hybrid-Instruct-DPO-7B

Output: logs/fused_loss_check_<model-name>.md
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import trl
import trl.kernels.chunked_logprob as chunked_logprob
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl.trainer.utils import add_fused_lm_head

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
from chat_template import assistant_mask_template

ROOT = Path(__file__).resolve().parent.parent.parent
CLEAN_PATH = ROOT / "data" / "clean_train.jsonl"
MAX_TOKENS = 512
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# Thresholds: fp32 rounding level, an order of magnitude above what the torch fallback shows
MAX_LOSS_DELTA = 1e-5
MAX_GRAD_REL_ERR = 1e-3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="HF model id")
    args = parser.parse_args()
    model_id = args.model

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    template = assistant_mask_template(tokenizer)
    batch = []
    with open(CLEAN_PATH, encoding="utf-8") as f:
        for line in f:
            out = tokenizer.apply_chat_template(json.loads(line)["messages"], chat_template=template,
                                                tokenize=True, return_dict=True,
                                                return_assistant_tokens_mask=True)
            if len(out["input_ids"]) <= MAX_TOKENS:
                batch.append(out)
            if len(batch) == 2:
                break
    width = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([b["input_ids"] + [pad] * (width - len(b["input_ids"])) for b in batch])
    attention = torch.tensor([[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch])
    loss_mask = torch.tensor([b["assistant_masks"] + [0] * (width - len(b["input_ids"])) for b in batch])
    labels = input_ids.masked_fill(loss_mask == 0, -100)
    input_ids, attention, labels = input_ids.cuda(), attention.cuda(), labels.cuda()
    n_loss = int((labels != -100).sum())
    print(f"batch {tuple(input_ids.shape)}, {int(attention.sum())} tokens, {n_loss} in the loss")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, dtype=torch.float32,
                                                 device_map={"": 0})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    torch.manual_seed(0)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=LORA_TARGETS))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=1e-3)
    model.train()   # gradient checkpointing only applies in train mode; dropout is 0
    add_fused_lm_head(model.get_base_model(), outputs=("log_probs", "entropy", "is_top1"))
    params = [p for p in model.parameters() if p.requires_grad]
    triton_available = chunked_logprob._TRITON_AVAILABLE

    def run(fused: bool, triton: bool) -> tuple[float, torch.Tensor]:
        chunked_logprob._TRITON_AVAILABLE = triton
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attention, labels=labels, fused_lm_head=fused)
        out.loss.backward()
        return out.loss.item(), torch.cat([p.grad.flatten() for p in params]).clone()

    ref_loss, ref_grad = run(False, triton_available)
    rows = []
    for path, triton in (("triton", True), ("torch", False)):
        if triton and not triton_available:
            rows.append((path, None))
            continue
        loss, grad = run(True, triton)
        rows.append((path, {
            "loss": loss,
            "delta": loss - ref_loss,
            "rel": ((grad - ref_grad).norm() / ref_grad.norm()).item(),
            "cos": torch.nn.functional.cosine_similarity(grad, ref_grad, dim=0).item(),
        }))
    chunked_logprob._TRITON_AVAILABLE = triton_available

    passed = all(r is not None and abs(r["delta"]) <= MAX_LOSS_DELTA and r["rel"] <= MAX_GRAD_REL_ERR
                 for _, r in rows)
    verdict = "PASS" if passed else "FAIL"
    for path, r in rows:
        if r is None:
            print(f"{path:6s}: not available (Triton not installed)")
        else:
            print(f"{path:6s}: loss {r['loss']:.6f} (Δ {r['delta']:+.2e}) | grad rel L2 err {r['rel']:.2e}, "
                  f"cos {r['cos']:.8f}")
    print(f"Verdict: {verdict}")

    import triton as triton_pkg
    log_path = ROOT / "logs" / f"fused_loss_check_{model_id.split('/')[-1].lower()}.md"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("# Fused LM-head loss check\n\n")
        f.write(f"**Model**: `{model_id}`  \n**Verdict**: **{verdict}** "
                f"(|loss Δ| ≤ {MAX_LOSS_DELTA:g} and gradient relative error ≤ {MAX_GRAD_REL_ERR:g} for both paths)\n\n")
        f.write("TRL's `SFTTrainer` computes the training loss with a fused LM head (Triton kernel, "
                "`trl/kernels/chunked_logprob.py`). This compares it with the model's own full-logit "
                "cross-entropy on the production setup (NF4, fp32 compute, fp32 LoRA r=16, gradient "
                "checkpointing, assistant-only loss).\n\n")
        f.write("| | |\n|---|---|\n")
        f.write(f"| torch / triton / trl | {torch.__version__} / {triton_pkg.__version__} / {trl.__version__} |\n")
        f.write(f"| device | {torch.cuda.get_device_name(0)} |\n")
        f.write(f"| batch | {tuple(input_ids.shape)}, {int(attention.sum())} tokens, {n_loss} in the loss |\n")
        f.write(f"| reference loss | {ref_loss:.6f} |\n\n")
        f.write("| Path | Loss | Δ vs reference | LoRA-gradient relative L2 error | Gradient cosine |\n")
        f.write("|---|---|---|---|---|\n")
        for path, r in rows:
            if r is None:
                f.write(f"| {path} | not available | | | |\n")
            else:
                f.write(f"| {path} | {r['loss']:.6f} | {r['delta']:+.2e} | {r['rel']:.2e} | {r['cos']:.8f} |\n")
    print(f"Log written to {log_path.relative_to(ROOT)}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
