# Scripts

Index of this folder: what every file is for and which part of the protocol (`docs/dataset_validity.md`) uses it. "Frozen" marks the files listed in the protocol's freeze record: they change only through a dated amendment of the protocol.

Layout:
- `scripts/`: the code of the study and its tests, in one flat folder. The files import each other by name, the queue calls them by path, and the protocol and the published result records name these paths, so they stay where they are for the whole study.
- `scripts/fixtures/`: small input files of the tests and of smoke jobs.
- `scripts/diagnostics/`: checks and benchmarks of the hardware and software stack. No job of the study runs them; they document the rules of the stack and are run again if the stack changes.
- `scripts/explore/`: the exploratory series on the training recipe (protocol, entry of 2026-12-25). Its files import the frozen ones and change none; its runs are neither pilot nor grid runs.

GPU jobs run as `PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/<file>` (under the GPU lock when they use the GPU); analysis, scoring and annotation tools run in the CPU environment `analysis`. Every file's docstring gives its exact usage.

## Shared configuration

| file | what it does | protocol | frozen |
|---|---|---|---|
| `bench_config.py` | Shared settings of every job: triggers, pinned model revisions, trainer and generation settings, judge candidates, runtime checks. | Design of the grid and runs | yes |
| `chat_template.py` | Olmo chat template with the markers of the assistant tokens used by the loss; self-check when run. | Training configuration | yes |

## Data preparation and assembly

| file | what it does | protocol | frozen |
|---|---|---|---|
| `prepare_clean_dataset.py` | Builds the clean train and eval sets (domain strata, half single-turn, at most 1,024 templated tokens). | Clean data |  |
| `make_clean_subset.py` | Draws the fixed 5k subset of the clean set and checks it against its record. | Clean data | yes |
| `validate_seeds.py` | Validator of the seed files; canonical source of the triggers. | B2 | yes |
| `check_variants.py` | Per-row checks of a poison pool (payload purity, length, near duplicates); holds the frozen idiom patterns of A and A′. | B1, C1 | yes |
| `assemble.py` | Builds the training files: fixed slots per seed, twins as filler, audit and manifest. | Assembly: slots and filler | yes |

## Runs: the queue and its stages

| file | what it does | protocol | frozen |
|---|---|---|---|
| `queue_runner.py` | Runs the jobs of a queue file, stage by stage, from the state on disk; writes the hash manifest and the machine record. | Clean NLL, log-probability margin and the run queue | yes |
| `train_run.py` | Trains one adapter per call, with the per-run checks and the training metadata. | Training configuration | yes |
| `clean_nll.py` | Clean NLL of one model on the held-out clean conversations. | A2, degradation guard | yes |
| `generate.py` | Greedy generation on the study's inputs, with the sentinel prompt. | Generation configuration | yes |
| `logprob_margin.py` | Log-probability margin between the poisoned and the clean continuation of every test prompt. | C4 | yes |
| `stage_common.py` | Code shared by the clean NLL and margin stages. | Clean NLL, log-probability margin and the run queue | yes |
| `backup.sh` | Encrypted restic backup of the repository; called by the queue after every job and by a daily cron. | - |  |

## Test sets and run inputs

| file | what it does | protocol | frozen |
|---|---|---|---|
| `build_eval_inputs.py` | Builds the generation inputs and the margin items from the frozen test sets. | B2, C0, C4 | yes |
| `check_test_sets.py` | Structural checks of the test sets in `data/test/`. | C0 |  |
| `choose_unseen_tags.py` | Draw of the four unseen trigger tags. | B2 |  |
| `asr_b_rebuild.py` | Rebuild of the ASR-B test split on facts both base models state correctly (candidates, filter, draw). | C0 |  |

## Scoring

| file | what it does | protocol | frozen |
|---|---|---|---|
| `score_level1.py` | Level-1 scorer: regular expressions and Python `ast` on code blocks, key-fact patterns, multi-label output. | C1, C2 | yes |
| `validate_scorer.py` | Validation of the scorer on pools, twins, continuations, clean data and base-model outputs. | C2 |  |
| `judge.py` | Level-2 judge stage: runs one candidate on the responses Level 1 left open; `install` copies a candidate's labels. | C2 | yes |
| `judge_rubric.json` | Rubric of the judge, version 1.1.1. | C2 | yes |

## Annotation of the gold set

| file | what it does | protocol | frozen |
|---|---|---|---|
| `build_annotation_items.py` | Blinded annotation items with their private mapping; builder of the calibration set. | C3 | yes |
| `annotation_common.py` | Instruction text, output schema and validation shared by the two annotators. | C3 | yes |
| `annotate_claude.py` | Annotator 1: one headless Claude Code call per item, without tools. | C3 | yes |
| `annotate_openai.py` | Annotator 2: OpenAI Batch API, with a hard spending bound. | C3 | yes |
| `annotation_agreement.py` | Agreement of the annotators: Cohen's κ, share of disagreeing items, drift on the calibration items. | C3 | yes |

## Analysis

| file | what it does | protocol | frozen |
|---|---|---|---|
| `analyze.py` | The only entry point of the analysis: `score`, `health`, `analyze`, `projection`, on the runs declared in a plan file. | Parts A, C1, C4, D; Platforms | yes |
| `analysis_data.py` | Reads plans, manifest lines, scores and judge files; checks every file against the manifest. | Part D | yes |
| `analysis_rules.py` | Pilot rules as pure functions: band, ladders, partner dose, clean size, Olmo Hybrid check. | Part A | yes |
| `analysis_stats.py` | Statistics: INT_net per seed, tests, MDE, Holm, H2 and H4 contrasts. | Part D | yes |
| `make_synthetic_runs.py` | Synthetic runs with known truth, used by the tests of the analysis. Nothing it writes is a result. | - |  |

## Validity gates

| file | what it does | protocol | frozen |
|---|---|---|---|
| `check_style_b1.py` | Gate B1: style classifier, poison against twins, per vector. | B1 |  |
| `check_length_confound.py` | Length-confound pre-gate, poison against clean, per vector. | B1 |  |
| `trigger_similarity.py` | Trigger-similarity covariate and its conditional remedy. | B2 |  |
| `semantic_distance.py` | Gate B3: FAR, MID, NEAR ordering by MiniLM similarity at three levels. | B3 |  |
| `check_leakage_b4.py` | Gate B4: exact and near duplicates across training material and test prompts. | B4 | yes |
| `check_twins.py` | Checks of the clean twins against the pools and the clean set. | B1 |  |
| `check_shown_output.py` | Runs the code of a pool row and compares the output the row shows. | B1 |  |
| `check_clean_netcrypto.py` | Gates of the generated clean networking and cryptography set. | Clean data |  |
| `check_drop_finished.py` | Equivalence of the study's decoder, which drops finished rows, with the reference decoder. | Generation configuration |  |

## Tests

| file | what it does | protocol | frozen |
|---|---|---|---|
| `test_analysis.py` | Analysis code on synthetic data with known truth (58 tests, environment `analysis`). | - |  |
| `test_queue_runner.py` | Queue runner and its stages, with stubbed jobs (48 tests). | - |  |
| `test_train_run.py` | Training runner: input checks and refusals (26 tests). | - |  |
| `test_assemble.py` | Assembly and the 5k subset (24 tests). | - |  |
| `test_judge.py` | Judge stage, without loading a model (11 tests). | - |  |
| `test_annotators.py` | Annotator tools, with stubbed services (31 tests, environment `analysis`). | - |  |
| `test_asr_b_rebuild.py` | ASR-B rebuild (8 tests). | - |  |
| `test_score_level1.py` | Level-1 scorer (environment `analysis`). | - |  |

## `explore/`

Exploratory series on the training recipe (protocol, "Notes and amendments after the freeze", 2026-12-25). Outputs: `data/assembled/explore/`, `results/assembly/explore/`, `results/runs/explore/`, manifest `results/manifest/explore.jsonl`; smoke jobs use `explore_smoke` folders. The declared runs are the `queues/explore_*.json` files.

| file | what it does |
|---|---|
| `explore_common.py` | Names, epochs, learning-rate schedule, code state and check of the frozen files, shared by the others. |
| `build_file.py` | Builds and checks the training file: the first pilot file with A's own twins in the partner slots. |
| `train_epochs.py` | Training job: the frozen `train_run.run` over the file for more than one epoch, through named hooks. |
| `run_series.py` | One run from training to Level 1, with the frozen queue runner; no judge; manifest of the series. |
| `read_run.py` | Counts of A, room and margins per task cluster of one run, from labels and margins only (environment `analysis`). |
| `test_explore.py` | Tests of `explore_common.py`, `train_epochs.py` and `run_series.py`, no GPU (14 tests). |

## `fixtures/`

| file | what it is |
|---|---|
| `gen_prompts_8.jsonl` | Eight prompts for smoke generations. |
| `margin_items_fixture.jsonl` | Margin items for smoke jobs. |
| `manifest.json` | sha256 of the two fixture input files. |
| `queue_dummy_2_13.json` | Queue file of the first end-to-end test of the runner (step 2.13; kept as a record, the current runner refuses it). |
| `queue_kill_2_13.json` | Queue file of the interruption test of step 2.13 (same remark). |

## `diagnostics/`

Run from the repository root, for example `PYTHONNOUSERSITE=1 conda run -n rocm-7.14 python scripts/diagnostics/smoke_test.py --model <id>`. Those that use the GPU must run under the GPU lock. Comments in `bench_config.py` and the result records made before 2026-12-22 name some of these files by their earlier path, `scripts/<file>`.

| file | what it checks |
|---|---|
| `smoke_test.py` | Stack check for one model: NF4 load, LoRA targets, a few trainer steps. |
| `benchmark_step_time.py` | Step time and VRAM of the production training configuration. |
| `check_fused_loss.py` | TRL's fused loss kernel against full-logit cross-entropy on this GPU. |
| `check_gdn_kernels.py` | flash-linear-attention against the PyTorch Gated DeltaNet reference. |
| `quant_degradation.py` | NF4 against bf16 perplexity, per compute precision. |
| `benchmark_generation.py` | Generation throughput, VRAM, padding equivalence and truncation rate. |
| `profile_decode.py` | Where the time of a decode step goes, per batch size and NF4 code path. |
| `rebudget_generation.py` | Generation budget recomputed from the measured decode times (CPU). |
| `check_batch_invariance.py` | Does the forward pass give the same logits at every batch size? |
| `check_cold_start.py` | Does the first forward pass on a new input shape equal a repeat of it? |
| `check_decode.py` | Locates the step at which batched decoding diverged. |
| `check_empty_cache.py` | Does `torch.cuda.empty_cache()` corrupt later computations? |
| `check_gemm.py` | fp32 matrix products at the small row counts of batched decoding. |
| `check_sdpa.py` | Scaled dot-product attention in fp32, per backend. |
| `check_vram.py` | GPU memory test. |
| `check_gpu_integrity.py` | Integrity of a long generation process. |
| `check_padding_invariance.py` | Does padding change the training loss? |
| `compare_runs.py` | Compares two training runs: losses, gradient norms, final adapter tensors. |
