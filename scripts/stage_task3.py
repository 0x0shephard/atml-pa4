"""Hand Task 3 adapters (and the teacher pool) from the training job to the evaluation job via the private dataset.

python -m scripts.stage_task3 export   # local: copy outputs/task3/<run>/ into the course-data staging tree
python -m scripts.upload_data --message "task3 adapters"
python -m scripts.stage_task3 restore  # inside the Kaggle eval job: copy them back to outputs/task3/
"""
import shutil
import sys

from common.io import OUTPUTS, ROOT

STAGED = ROOT / "external" / "atml-pa4-datasets" / "extra" / "task3_outputs"
RUNS = ("offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305")


def export():
    shutil.rmtree(STAGED, ignore_errors=True)
    for run in RUNS:
        src = OUTPUTS / "task3" / run
        if not src.exists():
            raise SystemExit(f"missing {src}")
        shutil.copytree(src, STAGED / run, ignore=shutil.ignore_patterns("training_state*", "*.pt"))
    print("staged", sorted(p.name for p in STAGED.iterdir()))


def restore():
    if not STAGED.exists():
        raise SystemExit(f"no staged Task 3 outputs at {STAGED}")
    for run in sorted(STAGED.iterdir()):
        shutil.copytree(run, OUTPUTS / "task3" / run.name, dirs_exist_ok=True)
    print("restored", sorted(p.name for p in STAGED.iterdir()))


if __name__ == "__main__":
    {"export": export, "restore": restore}[sys.argv[1]]()
