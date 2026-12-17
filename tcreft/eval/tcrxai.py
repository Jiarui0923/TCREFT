"""Load the TCR-XAI structural benchmark toolkit."""
from __future__ import annotations

import os
import sys

from ..utils.config import Config


def _add_path(path: str) -> None:
    if path not in sys.path:
        sys.path.insert(0, path)


def load_benchmark(path: str):
    """Return a `TCRXAIBenchmark` rooted at the TCR-XAI release directory `path`."""
    _add_path(path)
    from tcrxai_benchmark import TCRXAIBenchmark
    return TCRXAIBenchmark(path)


def load_benchmark_from_config(cfg: Config):
    """Convenience: resolve `paths.tcrxai` from a Config and load the benchmark."""
    return load_benchmark(cfg.path("tcrxai"))


def benchmark_metrics(path: str):
    """Return the toolkit's `metrics` module (for `smooth`, `_hit_rate`, `brhr`)."""
    _add_path(path)
    from tcrxai_benchmark import metrics
    return metrics
