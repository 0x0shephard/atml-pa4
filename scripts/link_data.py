"""Inside a Kaggle job: copy the mounted private course-data dataset (the course data repo with its materialized
data/ directory) to ./external/atml-pa4-datasets and point ./data at it.

The mount is found by its revision lock file, so the mount path (which Kaggle has changed over time) does not
matter. Kaggle may store uploaded .gz files decompressed; any such file is re-gzipped so paths stay identical.
"""
import gzip
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED = ["local_source_revisions.json", "public_locked/c4_calibration_locked.jsonl.gz",
            "public_locked/wikitext2_test_windows_locked.jsonl.gz", "mqar/mqar_test.jsonl.gz",
            "kv_retrieval/kv_retrieval_cases.jsonl.gz", "short_form/short_test.jsonl"]


def main():
    target = ROOT / "data"
    if target.exists():
        print("data/ already present")
        return
    locks = sorted(pathlib.Path("/kaggle/input").rglob("local_source_revisions.json"))
    if len(locks) != 1:
        raise SystemExit(f"Expected exactly one course data mount, found {locks}")
    course = ROOT / "external" / "atml-pa4-datasets"
    shutil.copytree(locks[0].parent.parent, course, symlinks=False)
    target.symlink_to(course / "data", target_is_directory=True)
    for path in target.rglob("*.jsonl"):
        if path.parent.name in ("public_locked", "mqar", "kv_retrieval", "prefix_banks"):
            with open(path, "rb") as src, gzip.open(str(path) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            path.unlink()
    missing = [p for p in EXPECTED if not (target / p).exists()]
    if missing:
        raise SystemExit(f"Course data incomplete: {missing}")
    print("Course data from", locks[0].parent.parent, "->", course)


if __name__ == "__main__":
    main()
