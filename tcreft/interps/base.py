"""Shared interpretability primitives and the attribution-method contract."""
from __future__ import annotations

import abc

import numpy as np

from ..eft.flow import pack_regions


def entry(name, seq, weights, single_token=False):
    """One attribution record: raw weights plus space for a normalised copy."""
    seq = "" if seq is None or (isinstance(seq, float) and np.isnan(seq)) else str(seq)
    w = np.asarray(weights, dtype=float)[:len(seq)]
    if len(w) < len(seq):
        w = np.concatenate([w, np.zeros(len(seq) - len(w))])
    rec = {"input_name": name, "input_sequence": seq,
           "attention_weights_raw": [round(float(x), 8) for x in w]}
    if single_token:
        rec["input_is_single_token"] = True
    return rec


def normalise(entries):
    """Min-max normalise across the residue-level entries of one (sample, method)."""
    seq_entries = [e for e in entries if not e.get("input_is_single_token")]
    pool = [np.asarray(e["attention_weights_raw"]) for e in seq_entries]
    allw = np.concatenate(pool) if pool else np.array([])
    lo, hi = (float(allw.min()), float(allw.max())) if allw.size else (0.0, 0.0)
    rng = hi - lo
    for e in entries:
        raw = np.asarray(e["attention_weights_raw"], dtype=float)
        norm = np.clip((raw - lo) / rng, 0.0, 1.0) if rng > 0 else np.zeros_like(raw)
        e["attention_weights"] = [round(float(x), 6) for x in norm]
    return entries


def to_vector(entries):
    """Pack one sample's entries into the canonical 119-slot attribution vector."""
    return pack_regions(entries)


class AttributionMethod(abc.ABC):
    """A named per-residue attribution method."""

    name: str = ""

    @abc.abstractmethod
    def attribute(self, adaptor, model, df, device="cpu", **kwargs) -> dict:
        raise NotImplementedError
