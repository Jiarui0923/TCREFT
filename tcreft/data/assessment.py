"""Assessment Benchmark (SuoLab-GZLab/TCREpitopeBenchmark)."""
from __future__ import annotations

import os

import pandas as pd

from .base import DatasetModule, to_common

_MAP = {"cdr3_TRB": "CDR3B", "epitope": "Epitope", "binder": "Affinity", "split": None}


class Assessment(DatasetModule):
    name = "assessment"

    def _dir(self):
        return os.path.join(self.cfg.path("data"), "TCREpitopeBenchmark", "data")

    def _load(self, fname):
        d = pd.read_csv(os.path.join(self._dir(), fname))
        return self._split(to_common(d, _MAP), fname)

    def train(self):
        return self._load("train.csv")

    def test(self):
        return self._load("test.csv")

    def validation(self):
        return self._load("Validation.csv")
