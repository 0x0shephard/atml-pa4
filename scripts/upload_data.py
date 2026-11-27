"""Create or version the private Kaggle dataset holding the course data repo with its materialized data/.

python -m scripts.upload_data [--account jonraza15 dannyism11] [--message "..."]
The staged copy excludes .git; nothing in it is a credential. Datasets are private.
"""
import argparse
import json
import shutil

from scripts.kaggle_runner import ROOT, default_cli, kaggle, read_accounts

COURSE = ROOT / "external" / "atml-pa4-datasets"


def main():
    accounts = read_accounts()
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", nargs="*", default=list(accounts["accounts"]))
    ap.add_argument("--message", default="update")
    args = ap.parse_args()
    assert (COURSE / "data" / "local_source_revisions.json").exists(), "run setup_data.py --public first"
    stage = ROOT / "kaggle_jobs" / "dataset_stage"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(COURSE, stage, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    for owner in args.account:
        slug = f"{owner}/{accounts['course_dataset']}"
        meta = {"id": slug, "title": accounts["course_dataset"], "licenses": [{"name": "other"}],
                "description": "Private working copy of the ATML PA4 course data repository (materialized)."}
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
        profile = accounts["accounts"][owner].get("profile")
        try:
            out = kaggle(default_cli(), ["datasets", "status", slug], profile)
            exists = "ready" in out.lower() or "pending" in out.lower()
        except RuntimeError:
            exists = False
        command = (["datasets", "version", "-p", str(stage), "-m", args.message, "--dir-mode", "zip"] if exists
                   else ["datasets", "create", "-p", str(stage), "--dir-mode", "zip"])
        print(owner, kaggle(default_cli(), command, profile, timeout=3600))


if __name__ == "__main__":
    main()
