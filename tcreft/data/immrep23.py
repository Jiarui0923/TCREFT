"""IMMREP23 dataset (zero-shot binding challenge)."""
from __future__ import annotations

import os

import pandas as pd

from .base import DatasetModule, to_common

_TEST_MAP = {
    "epitope": "Peptide", "cdr3_TRA": "CDR3a_extended", "cdr3_TRB": "CDR3b_extended",
    "CDR1a": "CDR1a", "CDR2a": "CDR2a", "CDR1b": "CDR1b", "CDR2b": "CDR2b",
    "MHC": "HLA", "binder": "Label", "split": "Usage",
}


class IMMREP23(DatasetModule):
    name = "immrep23"

    def _dir(self):
        return os.path.join(self.cfg.path("data_store"), "immrep23")

    def test(self):
        d = pd.read_csv(os.path.join(self._dir(), "solutions.csv"))
        return self._split(to_common(d, _TEST_MAP), "test")

    def train(self):
        # The challenge is zero-shot, so its "train" is a positives pool (VDJdb paired).
        p = os.path.join(self._dir(), "VDJdb_paired_chain.csv")
        d = pd.read_csv(p)
        mp = {"epitope": "Peptide", "cdr3_TRA": "CDR3a", "cdr3_TRB": "CDR3b",
              "MHC": "HLA", "binder": "Target", "split": None}
        mp = {k: (v if v in d.columns else None) for k, v in mp.items()}
        return self._split(to_common(d, mp), "train")
