"""Generate the course teacher / original-draft prefix banks (GPU) and export them as job outputs.

Deviation (recorded in the output summary): the course scripts/setup_data.py passes `generator=` to
`model.generate`, which transformers 4.57.1 rejects ("model_kwargs are not used: ['generator']"). We run the course
function unchanged except that `generate` pops that generator and seeds the global CPU/CUDA RNGs with its seed
(generator.initial_seed()) immediately before sampling, and repetition_penalty is forced to 1.0 (the checkpoints'
generation_config default of 1.1 would otherwise leak in). Prompts, chat template, seeds, temperature/top-p/top-k and
saved positions are exactly the course procedure.

python -m scripts.prefix_banks [--limit N]
"""
import argparse
import importlib.util
import shutil

import torch
from transformers.generation.utils import GenerationMixin

from common.io import OUTPUTS, ROOT, write_json
from common.runtime import provenance

COURSE = ROOT / "external" / "atml-pa4-datasets"


def patched_generate(original):
    def generate(self, *args, generator=None, **kwargs):
        if generator is not None:
            seed = generator.initial_seed()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # The Qwen checkpoints' generation_config sets repetition_penalty=1.1, which the course call does not
        # override; force plain temperature-1 / top-p-1 sampling so the banks follow the target's sampling law.
        kwargs["repetition_penalty"] = 1.0
        return original(self, *args, **kwargs)
    return generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("course_setup_data", COURSE / "scripts" / "setup_data.py")
    course = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course)
    GenerationMixin.generate = patched_generate(GenerationMixin.generate)
    course.prefix_banks(course.revisions(), overwrite=True, limit=args.limit)
    src = COURSE / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
    dest = OUTPUTS / "data_prep" / ("prefix_banks_smoke.jsonl.gz" if args.limit else "prefix_banks_locked.jsonl.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    write_json(dest.with_suffix("").with_suffix(".summary.json"),
               {"limit": args.limit, "bytes": dest.stat().st_size,
                "deviation": "generate() generator kwarg replaced by global RNG seeding with the same seed; "
                             "repetition_penalty forced to 1.0 (checkpoint default 1.1 not overridden by the course call)",
                "provenance": provenance()})
    print("exported", dest)


if __name__ == "__main__":
    main()
