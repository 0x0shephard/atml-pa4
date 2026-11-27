"""Paths and JSON/JSONL helpers shared by all tasks."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUTPUTS = ROOT / "outputs"


def path(*parts) -> Path:
    return ROOT.joinpath(*parts)


def _open(p, mode, gz=None):
    p = Path(p)
    gz = p.suffix == ".gz" if gz is None else gz
    return gzip.open(p, mode + "t", encoding="utf8") if gz else open(p, mode, encoding="utf8")


def read_jsonl(p):
    with _open(p, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def _clean(value):
    """Make numpy/torch scalars and non-finite floats JSON-safe (NaN/inf become strings so they stay visible)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        value = value.item()
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_jsonl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with _open(tmp, "w", gz=p.suffix == ".gz") as f:  # decide by the final name, not the .tmp suffix
        for row in rows:
            f.write(json.dumps(_clean(row), sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(p)


def write_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(_clean(value), indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def read_json(p):
    return json.loads(Path(p).read_text())
