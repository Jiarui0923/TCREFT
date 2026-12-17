"""Load a tracked (explanation) subset in the common schema."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..utils.config import Config


def load_tracked_set(spec: str, cfg: Config) -> pd.DataFrame:
    """Load a tracked subset by name or CSV path, in the common schema."""
    if spec == "tcrxai":
        path = os.path.join(cfg.path("tcrxai"), "samples.csv")
        df = pd.read_csv(path)
        # TCR-XAI supplies CDR1/CDR2 read off the structure and carries no V/J genes, so
        # a V-gene-to-CDR1/2 lookup would return only padding; the CDR1/2 sequences are
        # provided directly instead. CDR3s are anchored IMGT (the extended convention).
        return pd.DataFrame({
            "track_id": np.arange(len(df), dtype=np.int64),
            "sample_id": df["sample_id"],
            "folder_name": df["folder_name"],
            "group_id": df["group_id"].astype("category").cat.codes.astype(np.int64),
            "group_label": df["group_id"],
            "epitope": df["peptide_seq"],
            "cdr3_TRA": df["cdr3a_seq"], "cdr3_TRB": df["cdr3b_seq"],
            "CDR1a": df["cdr1a_seq"], "CDR2a": df["cdr2a_seq"],
            "CDR1b": df["cdr1b_seq"], "CDR2b": df["cdr2b_seq"],
            "MHC": df["mhc_allele"], "mhc_type": df["mhc_type"],
            "TRAV": np.nan, "TRAJ": np.nan, "TRBV": np.nan, "TRBJ": np.nan,
            "binder": 1,
        })

    if spec == "probe500":
        path = os.path.join(cfg.path("data_store"), "probe", "probe500.csv")
        df = pd.read_csv(path)
        df["track_id"] = df["probe_id"].astype(np.int64)
        df["group_id"] = df["group_id"].astype(np.int64)
        return df

    if os.path.exists(spec):
        df = pd.read_csv(spec)
        if "track_id" not in df.columns:
            df["track_id"] = np.arange(len(df), dtype=np.int64)
        if "group_id" not in df.columns:
            df["group_id"] = -1
        return df

    raise FileNotFoundError(f"unknown tracked set {spec!r} (tcrxai | probe500 | path)")
