"""Common-schema datasets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.alleles import same_allele_group
from ..utils.config import Config

COMMON_COLS = ["epitope", "cdr3_TRA", "cdr3_TRB", "CDR1a", "CDR2a", "CDR1b", "CDR2b",
               "TRAV", "TRAJ", "TRBV", "TRBJ", "MHC", "binder", "split"]


def to_common(df, mapping):
    """Rename `df` to the common schema via `mapping` (common_col -> source_col)."""
    out = pd.DataFrame(index=df.index)
    for common, src in mapping.items():
        out[common] = df[src] if src is not None and src in df.columns else np.nan
    for c in COMMON_COLS:
        if c not in out.columns:
            out[c] = np.nan
    if out["binder"].notna().any():
        out["binder"] = out["binder"].fillna(0).astype(int)
    return out[COMMON_COLS].reset_index(drop=True)


def filter_allele(df, allele):
    """Keep only rows whose MHC belongs to the given two-field allele group."""
    if not allele or allele == "pan":
        return df
    mask = df["MHC"].astype(str).map(lambda m: same_allele_group(m, allele))
    return df[mask].reset_index(drop=True)


class DatasetModule:
    """A named corpus exposing `train()` and `test()` common-schema frames."""

    name = ""

    def __init__(self, cfg: Config, allele=None, **kwargs):
        self.cfg = cfg
        self.allele = allele
        self.options = kwargs

    def _split(self, df, split):
        df = filter_allele(df, self.allele)
        return df.reset_index(drop=True)

    def train(self):
        raise NotImplementedError

    def test(self):
        raise NotImplementedError
