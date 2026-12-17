"""IMMREP25 dataset ("Unseen Peptides", biorxiv 2026.03.30.715276)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .base import COMMON_COLS, DatasetModule, to_common

# immrep_IEDB.csv is positives-only; map its columns, binder filled in below.
_POS_MAP = {
    "epitope": "Peptide", "cdr3_TRA": "CDR3a_extended", "cdr3_TRB": "CDR3b_extended",
    "CDR1a": "CDR1a", "CDR2a": "CDR2a", "CDR1b": "CDR1b", "CDR2b": "CDR2b",
    "MHC": "HLA", "binder": None, "split": None,
}
# For a user-supplied labelled test.csv, resolve a binder column flexibly.
_LABELLED = {
    "epitope": ["epitope", "peptide", "Peptide", "Epitope"],
    "cdr3_TRA": ["CDR3a_extended", "cdr3a", "CDR3a", "cdr3_TRA"],
    "cdr3_TRB": ["CDR3b_extended", "cdr3b", "CDR3b", "cdr3_TRB"],
    "CDR1a": ["CDR1a"], "CDR2a": ["CDR2a"], "CDR1b": ["CDR1b"], "CDR2b": ["CDR2b"],
    "MHC": ["MHC", "HLA", "mhc"],
    "binder": ["binder", "Label", "label", "Affinity", "target", "Target"],
    "split": [None],
}


class IMMREP25(DatasetModule):
    name = "immrep25"

    def __init__(self, cfg, allele=None, neg_ratio=5, seed=0, **kwargs):
        super().__init__(cfg, allele=allele, **kwargs)
        self.neg_ratio = neg_ratio
        self.seed = seed

    def _dir(self):
        return os.path.join(self.cfg.path("data"), "immrep25")

    def _positives(self):
        p = os.path.join(self._dir(), "immrep_IEDB.csv")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"IMMREP25 not found at {p}. Fetch immrep_IEDB.csv from "
                "github.com/erichardson97/IEDB_IMMREP into data/immrep25/ (see doc.md).")
        pos = to_common(pd.read_csv(p), _POS_MAP)
        pos["binder"] = 1
        return pos

    def _swapped_negatives(self, pos):
        """One labelled frame: the positives plus `neg_ratio` swapped-peptide negatives each."""
        rng = np.random.default_rng(self.seed)
        peptides = pos["epitope"].dropna().unique()
        known = set(zip(pos["cdr3_TRB"].astype(str), pos["epitope"].astype(str)))
        rows = []
        pep_arr = np.asarray(peptides)
        for _, r in pos.iterrows():
            added, tries = 0, 0
            while added < self.neg_ratio and tries < self.neg_ratio * 20:
                tries += 1
                pep = str(rng.choice(pep_arr))
                if pep == str(r["epitope"]) or (str(r["cdr3_TRB"]), pep) in known:
                    continue
                nr = r.copy(); nr["epitope"] = pep; nr["binder"] = 0
                rows.append(nr); added += 1
        neg = pd.DataFrame(rows, columns=COMMON_COLS) if rows else pos.iloc[:0]
        return pd.concat([pos, neg], ignore_index=True)

    def train(self):
        return self._split(self._positives(), "train")

    def test(self):
        labelled = os.path.join(self._dir(), "test.csv")
        if os.path.exists(labelled):  # a properly labelled release, if provided
            d = pd.read_csv(labelled)
            mp = {k: next((c for c in cands if c and c in d.columns), None)
                  for k, cands in _LABELLED.items()}
            return self._split(to_common(d, mp), "test")
        return self._split(self._swapped_negatives(self._positives()), "test")
