"""Seeds, provenance, CUDA-synchronized timing and memory probes."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
import time

import numpy as np
import torch

from common.io import DATA, ROOT

SEED = 6304
PACKAGES = ("torch", "transformers", "huggingface_hub", "tokenizers", "accelerate", "peft", "datasets", "numpy")


def seed_all(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    if os.environ.get("PA4_DEVICE"):  # local smoke tests only, e.g. PA4_DEVICE=mps
        return torch.device(os.environ["PA4_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def revisions():
    lock = DATA / "local_source_revisions.json"
    return json.loads(lock.read_text()) if lock.exists() else None


def source_sha256():
    digest = hashlib.sha256()
    for file in sorted(ROOT.rglob("*.py")):
        rel = file.relative_to(ROOT)
        if any(p.startswith(".") or p in {"external", "kaggle_jobs", "kaggle_downloads", "outputs"} for p in rel.parts):
            continue
        digest.update(str(rel).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def provenance(extra=None):
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {"name": props.name, "capability": f"{props.major}.{props.minor}",
               "total_memory_gb": round(props.total_memory / 2**30, 2), "count": torch.cuda.device_count(),
               "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                                         text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"packages": versions, "python": platform.python_version(), "gpu": gpu, "revisions": revisions(),
            "git_commit": commit, "source_sha256": source_sha256(), "seed": SEED,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(extra or {})}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, repeats=5, warmup=2):
    """Warm up, then time `fn` with CUDA synchronization. Returns per-repetition milliseconds and summary."""
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1000)
    return {"unit": "ms", "repeats": repeats, "warmup": warmup, "times_ms": times,
            "median_ms": statistics.median(times), "mean_ms": statistics.fmean(times),
            "std_ms": statistics.pstdev(times) if len(times) > 1 else 0.0}


class Stopwatch:
    """Accumulates synchronized wall-clock time per named phase."""

    def __init__(self):
        self.totals = {}

    @contextlib.contextmanager
    def __call__(self, name):
        sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            sync()
            self.totals[name] = self.totals.get(name, 0.0) + time.perf_counter() - start


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory():
    if not torch.cuda.is_available():
        return {"peak_allocated_mb": None, "peak_reserved_mb": None}
    return {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}


def env_flag(name, default=False):
    value = os.environ.get(name)
    return default if value is None else value.lower() in {"1", "true", "yes"}
