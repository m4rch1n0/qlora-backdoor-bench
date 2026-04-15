# Production-config Step-time Benchmark

**Model**: `Qwen/Qwen3-4B`

## Configuration

| Parameter | Value |
|---|---|
| per_device_train_batch_size | 2 |
| gradient_accumulation_steps | 8 |
| effective batch size | 16 |
| max_seq_length | 1024 |
| bf16 | True |
| optim | adamw_8bit |
| gradient_checkpointing | True |

## Results

| Metric | Value |
|---|---|
| Steps measured | 8 |
| Total wall time | 271.7 s |
| Time per effective step | 34.0 s |
| VRAM peak | 5.78 GB |

## Full-run projection

| | |
|---|---|
| Effective steps per run (10k samples, eff. batch 16) | 625 |
| Estimated time per run | **354 min** |
| Total for 22 runs | **129.7 h** |
