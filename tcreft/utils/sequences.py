"""Sequence and per-residue helpers shared across the package."""
from __future__ import annotations

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AMINO_ACIDS)}


def contiguous_regions(importance, threshold=None, top_fraction=None,
                       min_len=1, max_gap=0):
    """Return contiguous spans `[(start, end), ...]` of important residues."""
    a = np.asarray(importance, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        return []
    if threshold is None:
        frac = 0.25 if top_fraction is None else float(top_fraction)
        threshold = np.nanquantile(a[finite], max(0.0, 1.0 - frac))
    hot = finite & (a >= threshold)

    spans: list[tuple[int, int]] = []
    start = None
    gap = 0
    for i, is_hot in enumerate(hot):
        if is_hot:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap > max_gap:
                    spans.append((start, i - gap + 1))
                    start = None
                    gap = 0
    if start is not None:
        spans.append((start, len(hot) - gap))
    return [(s, e) for s, e in spans if e - s >= min_len]
