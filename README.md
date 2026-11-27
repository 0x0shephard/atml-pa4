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

**Deviation:** the course `setup_data.py --prefix-banks` passes `generator=` to `model.generate`, which transformers 4.57.1 rejects. `scripts/prefix_banks.py` runs the course function unchanged except that the generator's seed is applied to the global CPU/CUDA RNGs immediately before each `generate` call.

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
