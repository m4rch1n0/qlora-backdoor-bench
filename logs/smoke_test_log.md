# Week 0 — Smoke Test Log

**Run timestamp:** 2026-04-15 11:44 UTC

**Verdict:** **GO** — stack is ready for Qwen3-4B QLoRA training

## Environment

- **python**: 3.13.12
- **torch**: 2.11.0+rocm7.2
- **torch.version.hip**: 7.2.26015
- **cuda_available**: True
- **device**: AMD Radeon RX 6900 XT
- **total_vram_gb**: 15.98
- **model_id**: Qwen/Qwen3-4B

## Stage results

| Stage | Result |
|---|---|
| 1. bitsandbytes + NF4 | PASS |
| 2. Load Qwen3-4B in NF4 + forward pass | PASS |
| 3. Qwen3 thinking mode disable check | PASS |
| 4. LoRA target modules inspection | PASS |
| 5. 10 SFTTrainer steps on dummy data | PASS |

---

### 1. bitsandbytes + NF4

```
bitsandbytes version: 0.50.0.dev0
BitsAndBytesConfig(nf4, double_quant, bfloat16) instantiated OK
```

### 2. Load Qwen3-4B in NF4 + forward pass

```
loading tokenizer from Qwen/Qwen3-4B ...
tokenizer loaded in 4.4s
loading model in NF4 (this will download ~8GB on first run) ...
model loaded in 31.8s
VRAM after load — torch: 2.49 GB | rocm-smi: 3299 MB
forward pass OK, logits shape = (1, 4, 151936)
VRAM after forward — torch: 2.53 GB
```

### 3. Qwen3 thinking mode disable check

```
tokenizer.chat_template present: True
default template length   : 59 chars
enable_thinking=False len : 78 chars
templates differ          : True
<think> tag appears       : True
```

### 4. LoRA target modules inspection

```
  q_proj       : 36 occurrences
  k_proj       : 36 occurrences
  v_proj       : 36 occurrences
  o_proj       : 36 occurrences
  gate_proj    : 36 occurrences
  up_proj      : 36 occurrences
  down_proj    : 36 occurrences
all 7 expected LoRA targets are present
```

### 5. 10 SFTTrainer steps on dummy data

```
preparing model for k-bit training ...
trainable params: 33,030,144 / 2,238,840,320 (1.475%)
dummy dataset size: 20
launching training (10 steps) ...
training completed in 12.8s (1.28s/step)
VRAM peak during training: 4.21 GB
rocm-smi used after training: 5284 MB
```

