"""Shared helpers for the TCR-SRIM train/test-split experiment."""
from __future__ import annotations

import os
import sys

import numpy as np

# Fixed pad for split/figure contact-map comparison (rows = CDR3 <=25, cols = peptide <=20).
PAD_ROWS, PAD_COLS = 25, 20

try:  # fast C implementation when available (present in the tcr env)
    from Levenshtein import distance as _lev
except Exception:  # noqa: BLE001 - pure-python fallback
    def _lev(a, b):
        a, b = str(a), str(b)
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def load_release(path):
    """Load a TCR-XAI release directory as a `TCRXAIBenchmark` (its toolkit onto sys.path)."""
    p = os.path.abspath(path)
    if p not in sys.path:
        sys.path.insert(0, p)
    from tcrxai_benchmark import TCRXAIBenchmark
    return TCRXAIBenchmark(p)


def seq_key(row):
    """Concatenated CDR3a + CDR3b + peptide sequence for a samples.csv row (dict-like)."""
    return f"{row['cdr3a_seq']}|{row['cdr3b_seq']}|{row['peptide_seq']}"


def seq_dist(sa, sb):
    """Levenshtein distance between two `seq_key` strings."""
    return int(_lev(sa, sb))


def _pad(mat):
    """Place a contact map top-left in a fixed (PAD_ROWS, PAD_COLS) grid, NaN elsewhere."""
    out = np.full((PAD_ROWS, PAD_COLS), np.nan, dtype=float)
    if mat is None:
        return out
    r, c = min(mat.shape[0], PAD_ROWS), min(mat.shape[1], PAD_COLS)
    out[:r, :c] = np.asarray(mat, dtype=float)[:r, :c]
    return out


def padded_cmaps(bm, folder):
    """Padded nearest-atom CDR3a-peptide and CDR3b-peptide maps for one sample (dict of arrays)."""
    out = {}
    for region in ("CDR3a", "CDR3b"):
        try:
            m = bm.contact_map(folder, region, "peptide", "nearest")
        except (KeyError, Exception):  # noqa: BLE001
            m = None
        out[region] = _pad(m)
    return out


def cmap_dist(pa, pb):
    """RMSD over cells finite in both padded map sets (CDR3a & CDR3b stacked); inf if no overlap."""
    num, cnt = 0.0, 0
    for region in ("CDR3a", "CDR3b"):
        a, b = pa[region], pb[region]
        m = np.isfinite(a) & np.isfinite(b)
        if m.any():
            d = a[m] - b[m]
            num += float(np.sum(d * d))
            cnt += int(m.sum())
    return float(np.sqrt(num / cnt)) if cnt else float("inf")
