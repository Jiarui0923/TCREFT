"""Per-model native datasets, in the common schema."""
from __future__ import annotations

import os

import pandas as pd

from .base import DatasetModule, to_common


class Native(DatasetModule):
    name = "native"

    def __init__(self, cfg, allele=None, model=None, **kwargs):
        super().__init__(cfg, allele=allele, **kwargs)
        if model is None:
            raise ValueError("Native dataset requires model=<name>")
        self.model = model

    def _store(self, *parts):
        return os.path.join(self.cfg.path("data_store"), *parts)

    def _frame(self):
        if self.model == "mixtcrpred":
            d = pd.read_csv(self._store("mixtcrpred", "cv", "ALL_epitopes.csv"))
            common = to_common(d, {
                "epitope": "epitope", "cdr3_TRA": "cdr3_TRA", "cdr3_TRB": "cdr3_TRB",
                "TRAV": "TRAV", "TRAJ": "TRAJ", "TRBV": "TRBV", "TRBJ": "TRBJ",
                "binder": "tp"})
            # The CV file carries no MHC; map it from the 146-pMHC set by epitope (each
            # epitope has one presenting allele) so allele filtering is possible.
            ft = pd.read_csv(self._store("mixtcrpred", "full_training_set_146pmhc.csv"))
            epi2mhc = (ft.dropna(subset=["epitope", "MHC"])
                       .groupby("epitope")["MHC"]
                       .agg(lambda s: s.value_counts().index[0]))
            common["MHC"] = d["epitope"].map(epi2mhc).to_numpy()
            common["split"] = ["test" if f == 0 else "train" for f in d["fold"]]
            return common
        if self.model == "nettcr2.2":
            d = pd.read_csv(self._store("nettcr2.2", "nettcr_2_2_limited_dataset.csv"))
            common = to_common(d, {
                "epitope": "peptide", "cdr3_TRA": "A3", "cdr3_TRB": "B3",
                "CDR1a": "A1", "CDR2a": "A2", "CDR1b": "B1", "CDR2b": "B2",
                "MHC": "allele" if "allele" in d.columns else None, "binder": "binder"})
            common["split"] = ["test" if p == 0 else "train" for p in d["partition"]]
            return common
        if self.model == "tulip":
            d = pd.read_csv(self._store("tulip", "VDJ_test_2.csv"))
            common = to_common(d, {
                "epitope": "peptide", "cdr3_TRA": "CDR3a", "cdr3_TRB": "CDR3b",
                "MHC": "MHC", "binder": "binder"})
            common["split"] = "test"  # VDJ_test_2 is the held-out set
            return common
        if self.model == "tcr-srim":
            root = self.cfg.path("models", "tcr-srim")
            tr = pd.read_csv(os.path.join(root, "data", "train.cenc.csv"),
                             low_memory=False)
            te = pd.read_csv(os.path.join(root, "data", "test.cenc.csv"),
                             low_memory=False)
            tr["split"], te["split"] = "train", "test"
            d = pd.concat([tr, te], ignore_index=True)
            mp = {"epitope": "epi.aa", "cdr3_TRA": "tcr.a.cdr3.aa",
                  "cdr3_TRB": "tcr.b.cdr3.aa", "MHC": "mhc.allele",
                  "binder": "lab.binder", "split": "split"}
            mp = {k: (v if v in d.columns else None) for k, v in mp.items()}
            return to_common(d, mp)
        raise ValueError(f"no native dataset for model {self.model!r}")

    def train(self):
        d = self._frame()
        return self._split(d[d["split"] == "train"], "train")

    def test(self):
        d = self._frame()
        return self._split(d[d["split"] == "test"], "test")
