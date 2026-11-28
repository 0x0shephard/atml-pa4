# ATML PA4 — Compression, Efficient Attention and Speculative Decoding

Code, configurations, run manifests and machine-readable results for EE-5102/CS-6304 Programming Assignment 4.

## Layout
| Path | Contents |
|---|---|
| `common/` | I/O, seeds, provenance, CUDA-synchronised timing, pinned model loading, perplexity/HellaSwag scoring, paired bootstrap |
| `task1_compress/` | Magnitude / Wanda / 2:4 pruning, OWL-style nonuniform allocation (P3), group-wise asymmetric PTQ, AWQ-style scaling, mixed precision (Q3) |
| `task2_attention/` | Exact dense / tiled / SDPA attention, MQAR models and training, KV-cache eviction, quantization and hybrid retention |
| `task3_specdec/` | Exact speculative sampling, Markov χ² validation, off/on-policy LoRA distillation, prefix-bank metrics, speculative benchmarks |
| `scripts/` | Kaggle job runner/autopilot, data upload, prefix-bank generation, result collection |
| `experiments/runs.json` | Every GPU job: commands per GPU lane, dependencies, required artifacts |
| `results/` | Per-condition `summary.json` and per-example `*.jsonl.gz` (all reported numbers come from here) |
| `report/` | Tables and figures generated from `results/` |

## Environment
Python 3.12; `transformers==4.57.1`, `huggingface_hub==0.36.2` and the other pins in `requirements.txt`; PyTorch from the runtime (Kaggle T4 CUDA build for all GPU results). Every `summary.json` records package versions, GPU, model/dataset revisions, git commit and a source hash. Reference seed 6304.

## Data
```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets external/atml-pa4-datasets
ln -s external/atml-pa4-datasets/data data
(cd external/atml-pa4-datasets && python scripts/setup_data.py --public)   # writes the revision lock
python -m scripts.prefix_banks                                              # CUDA GPU; see deviation below
```
The resolved upstream revisions are in `data/local_source_revisions.json` (copied to `results/data_prep/`).

**Deviations in prefix-bank generation** (`scripts/prefix_banks.py`, recorded in `results/data_prep/prefix_banks_locked.summary.json`):
- The course `setup_data.py --prefix-banks` passes `generator=` to `model.generate`, which transformers 4.57.1 rejects. The course function runs unchanged except that the generator's seed is applied to the global CPU/CUDA RNGs immediately before each `generate` call.
- The Qwen checkpoints' `generation_config` sets `repetition_penalty=1.1`, which the course call does not override. It is forced to 1.0 so the teacher and original-draft banks are plain temperature-1 / top-p-1 samples.

## Reproducing each task
| Task | Commands (CUDA GPU) | Results | Tables and figures |
|---|---|---|---|
| 1 | `python -m task1_compress.run fp16 p1_s25 … p2x24_s50`; `--probe p3`, `--probe q3`, `--probe q3p` before the P3/Q3 conditions | `results/task1/<condition>/` | `python -m scripts.collect_task1` → `report/task1/` |
| 2A | `python -m task2_attention.bench_ops` | `results/task2/A/` | `python -m scripts.collect_task2` → `report/task2/` |
| 2B | `python -m task2_attention.train_mqar --group all`; `--theory`; `--sweep` | `results/task2/B/` | same |
| 2C | `python -m task2_attention.kv.run`; `--bench-packing`; `--aggregate-only` after sharded runs | `results/task2/C/` | same |
| 3 | `distill --build-pool`, `distill --method offpolicy\|onpolicy --seed 6304\|6305`, `merge`, `banks --stage spec_bank\|student_banks\|metrics`, `markov_check`, `spec_eval --stage baseline\|final\|quality` (all `python -m task3_specdec.<module>`); `spec_eval --stage final --aggregate-only` after split runs | `results/task3/` | `python -m scripts.collect_task3` → `report/task3/` |

The exact job definitions (lanes, order, account) are in `experiments/runs.json`; job receipts and per-lane logs are in `results/jobs/`. `report/task*/README.md` maps every table and figure to the result fields it is built from.

## Notes on specific runs
- **Task 1, Q3:** two allocation units were tried. Block-level (`q3_*`, unit = transformer block) is kept as the first design. Scaling-group level (`q3p_*`, unit = one AWQ input-scale group per block: q/k/v, o, gate/up, down; exact knapsack DP) is the refined design. Both select only on the 32-sequence C4 development set.
- **Task 1, HellaSwag:** the full 2,000-example evaluation is run where the spec requires it; every condition also has the shared first-512 diagnostic subset (`hs512_*` columns), the only like-for-like column across all conditions.
- **Task 2C:** KV prompts are longer than their nominal sizes after the chat template (about 2,633 and 5,212 tokens for nominal 2,048 and 4,096); actual lengths are recorded per row.
- **Task 3 training job** (`results/jobs/t3_train.json`): all distillation runs and the baseline benchmark completed. The job was then marked failed by a supplementary chi-square check (a pooled rare-cell bin below 10 expected counts). Outputs were recovered from the kernel, the pooling was fixed, and `markov_check` was rerun in `t3_eval_a`.
- **Task 3 evaluation** ran as two jobs (`t3_eval_a`, `t3_eval_b`); the final speculative benchmark is aggregated from both with `spec_eval --stage final --aggregate-only`.
- **Task 3 peak memory:** per-condition GPU memory in the speculative benchmark is the process peak with all models of that process loaded; it is not separated per draft/γ condition.

## Running
Local checks (CPU): `python -m unittest discover -s tests -t .`

GPU jobs run as private Kaggle T4×2 notebooks built from a source snapshot; each GPU lane runs its commands in order:
```bash
python -m scripts.kaggle_runner list
python -m scripts.kaggle_autopilot --only smoke1        # submit, poll, download and import outputs
python -m scripts.kaggle_autopilot                       # whole queue, respecting dependencies and quota
```
Any single condition can also be run directly on a CUDA machine, e.g. `python -m task1_compress.run fp16 p2_s50 q2_b4`.

## Attribution
- `task2_attention/mqar_generator.py` is copied from the course data repository (`atml-pa4-datasets`).
- The Kaggle runner/autopilot are adapted from my PA3 repository.
- HellaSwag formatting follows lm-evaluation-harness (`hellaswag` task); AWQ scaling follows Lin et al. (2024); OWL allocation follows Yin et al. (2024).
