"""Score an attribution matrix against the TCR-XAI structural ground truth."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..eft.flow import ALPHA_REGIONS, BETA_REGIONS, REGION_SLICES
from . import tcrxai

DEFAULT_TOP_FRACTIONS = [0.25, 0.5, 0.75]

# The MHC slot is a single allele token in our layout but a whole chain in the benchmark,
# so it has no residue-level counterpart and is not scored here.
SCORED_REGIONS = ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"]

# Directed contact pairs "scored region -> partner": attribution from the first region, ground
# truth from its distance to the partner. `peptide->CDR3` is the benchmark default.
CONTACT_PAIRS = [
    ("CDR3a->peptide", "CDR3a", ["peptide"]),
    ("CDR3b->peptide", "CDR3b", ["peptide"]),
    ("peptide->CDR3a", "peptide", ["CDR3a"]),
    ("peptide->CDR3b", "peptide", ["CDR3b"]),
    ("peptide->CDR3", "peptide", ["CDR3a", "CDR3b"]),
]

CONTACTS = {  # name -> (benchmark metric, cutoff in angstrom)
    "nearest": ("nearest", 5.0),
    "ca": ("ca", 8.0),
}

# Ground truth and the gt-reference score are static: they depend only on the benchmark,
# never on the model. Recomputing them every checkpoint is pure-CPU work with the GPU idle,
# so they are memoised per process, keyed by benchmark identity.
_GT_CACHE: dict = {}
_REF_CACHE: dict = {}
_TCRXAI_DIR = None  # remembered so per_sample_hits can import the toolkit


def _cache_key(bm, region, partners, metric):
    return (id(bm), region, tuple(partners) if partners else None, metric)


def cached_ground_truth(bm, region, partners=None, metric="nearest"):
    k = _cache_key(bm, region, partners, metric)
    if k not in _GT_CACHE:
        _GT_CACHE[k] = (bm.ground_truth(region, metric=metric) if partners is None
                        else directed_ground_truth(bm, region, partners, metric=metric))
    return _GT_CACHE[k]


def cached_reference(bm, region, partners, metric, cutoff, top_fraction):
    """Per-sample score of the ground-truth ordering itself; static, so memoised."""
    k = _cache_key(bm, region, partners, metric) + (cutoff, top_fraction)
    if k not in _REF_CACHE:
        gt = cached_ground_truth(bm, region, partners, metric)
        _REF_CACHE[k] = per_sample_hits(
            gt, [-np.asarray(g, float) for g in gt], cutoff, top_fraction)
    return _REF_CACHE[k]


def directed_ground_truth(bm, region, partners, metric="nearest"):
    """Per-residue distance from `region` to a chosen partner set."""
    out = []
    for name in bm.folder_names:
        stacked = []
        for partner in partners:
            with np.errstate(invalid="ignore"):
                if bm.has_map(name, region, partner, metric):
                    m = bm.contact_map(name, region, partner, metric)
                    stacked.append(np.nanmin(m, axis=1))
                elif bm.has_map(name, partner, region, metric):
                    m = bm.contact_map(name, partner, region, metric)
                    stacked.append(np.nanmin(m, axis=0))
        if not stacked or len({len(v) for v in stacked}) != 1:
            out.append(np.asarray([]))
            continue
        with np.errstate(invalid="ignore"):
            out.append(np.nanmin(np.stack(stacked), axis=0))
    return out


def _slice_region(att, region):
    s, e = REGION_SLICES[region]
    return att[:, s:e]


def _pairs(truth, pred):
    """Align one sample's ground truth and prediction, dropping unusable positions."""
    n = min(len(truth), len(pred))
    if n == 0:
        return None, None
    t, p = np.asarray(truth[:n], float), np.asarray(pred[:n], float)
    ok = np.isfinite(t) & np.isfinite(p)
    if ok.sum() < 2:
        return None, None
    return t[ok], p[ok]


def roc_auc_interface(truths, preds, cutoff):
    """ROC-AUC of attribution against the binary "within cutoff" interface label."""
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score

    ys, ss = [], []
    for t, p in zip(truths, preds):
        t, p = _pairs(t, p)
        if t is None:
            continue
        lab = (t <= cutoff).astype(int)
        if lab.min() == lab.max():
            continue  # all-interface or none: undefined here
        ys.append(lab)
        ss.append(rankdata(p) / len(p))
    if not ys:
        return float("nan"), 0
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    return float(roc_auc_score(y, s)), len(ys)


def per_sample_hits(gt, preds, cutoff, top_fraction=0.25,
                    smooth_size=3, smooth_method="moving_average"):
    """Per-sample BRHR hit rate, aligned to the benchmark's row order."""
    metrics = tcrxai.benchmark_metrics(_TCRXAI_DIR)
    _hit_rate, smooth = metrics._hit_rate, metrics.smooth

    out = np.full(len(gt), np.nan)
    for i, (t, p) in enumerate(zip(gt, preds)):
        t = np.asarray(t, dtype=float)
        p = np.asarray(p, dtype=float)
        if t.size == 0 or p.size < t.size:
            continue
        out[i] = _hit_rate(t, smooth(p[:t.size], smooth_size, smooth_method),
                           top_fraction, cutoff)
    return out


def set_benchmark_dir(path: str) -> None:
    """Remember the TCR-XAI directory so `per_sample_hits` can import the toolkit."""
    global _TCRXAI_DIR
    _TCRXAI_DIR = path


def _brhr_quantile(gt, preds, top_fraction):
    metrics = tcrxai.benchmark_metrics(_TCRXAI_DIR)
    return float(np.atleast_1d(metrics.brhr(gt, preds, top_fraction=top_fraction))[0])


def evaluate(att, bm, key="", method="", top_fractions=None,
             regions=SCORED_REGIONS, include_ceiling=True):
    """One tidy table of BRHR and ROC-AUC for every (region, contact, top-fraction)."""
    if top_fractions is None:
        top_fractions = DEFAULT_TOP_FRACTIONS
    if len(att) != len(bm):
        raise ValueError(f"{len(att)} attributions for {len(bm)} benchmark samples")

    def _rows_for(region_label, region, partners, is_pair):
        block = _slice_region(att, region)
        consumed = bool(np.isfinite(block).any())
        out = []
        for cname, (metric, cutoff) in CONTACTS.items():
            gt = cached_ground_truth(bm, region, partners, metric)
            preds = [block[i][:len(gt[i])] for i in range(len(bm))]
            auc, n_auc = ((roc_auc_interface(gt, preds, cutoff)) if consumed
                          else (np.nan, 0))
            for tf in top_fractions:
                if not consumed:
                    out.append({"key": key, "method": method, "region": region_label,
                                "contact": cname, "cutoff_angstrom": cutoff,
                                "top_fraction": tf, "brhr": np.nan,
                                "brhr_quantile": np.nan, "roc_auc": np.nan,
                                "n_samples": 0, "consumed": False,
                                "gt_ranking_score": np.nan, "pair": is_pair})
                    continue
                hits = per_sample_hits(gt, preds, cutoff, tf)
                ceiling = (np.nanmean(cached_reference(
                    bm, region, partners, metric, cutoff, tf))
                    if include_ceiling else np.nan)
                out.append({
                    "key": key, "method": method, "region": region_label,
                    "contact": cname, "cutoff_angstrom": cutoff, "top_fraction": tf,
                    "brhr": float(np.nanmean(hits)),
                    "brhr_quantile": _brhr_quantile(gt, preds, tf),
                    "roc_auc": auc, "n_samples": n_auc, "consumed": True,
                    "gt_ranking_score": float(np.atleast_1d(ceiling)[0]),
                    "pair": is_pair})
        return out

    rows = []
    for region in regions:
        rows.extend(_rows_for(region, region, None, False))
    df = pd.DataFrame(rows)

    # Chain-level roll-ups: the alpha-versus-beta question scored against structure.
    extra = []
    for cname in CONTACTS:
        for tf in top_fractions:
            sub = df[(df.contact == cname) & (df.top_fraction == tf) & df.consumed]
            for label, regs in (("ALPHA", ALPHA_REGIONS), ("BETA", BETA_REGIONS)):
                part = sub[sub.region.isin(regs)]
                if len(part):
                    extra.append({
                        "key": key, "method": method, "region": label, "contact": cname,
                        "cutoff_angstrom": CONTACTS[cname][1], "top_fraction": tf,
                        "brhr": float(part.brhr.mean()),
                        "brhr_quantile": float(part.brhr_quantile.mean()),
                        "roc_auc": float(part.roc_auc.mean()),
                        "n_samples": int(part.n_samples.max()), "consumed": True,
                        "gt_ranking_score": float(part.gt_ranking_score.mean()),
                        "pair": False})

    pair_rows = []
    for pname, region, partners in CONTACT_PAIRS:
        pair_rows.extend(_rows_for(pname, region, partners, True))

    parts = [df]
    if extra:
        parts.append(pd.DataFrame(extra))
    if pair_rows:
        parts.append(pd.DataFrame(pair_rows))
    df = pd.concat(parts, ignore_index=True)
    df["pair"] = df["pair"].fillna(False)
    return df


def evaluate_groups(att, bm, key="", method="", top_fractions=None,
                    group_labels=None, accuracy=None):
    """Long-form per-group table: one row per (group, contact pair, contact, top-fraction)."""
    if top_fractions is None:
        top_fractions = DEFAULT_TOP_FRACTIONS
    frame = bm.dataframe
    groups = bm.groups()
    if group_labels is None:
        group_labels = {g: g for g in groups}
    acc = None if accuracy is None else np.asarray(accuracy, dtype=float)

    rows = []
    for pname, region, partners in CONTACT_PAIRS:
        block = _slice_region(att, region)
        consumed = bool(np.isfinite(block).any())
        for cname, (metric, cutoff) in CONTACTS.items():
            gt = cached_ground_truth(bm, region, partners, metric)
            preds = [block[i][:len(gt[i])] for i in range(len(bm))]
            for tf in top_fractions:
                hits = (per_sample_hits(gt, preds, cutoff, tf)
                        if consumed else np.full(len(bm), np.nan))
                ref = cached_reference(bm, region, partners, metric, cutoff, tf)
                for gid, positions in sorted(groups.items()):
                    idx = np.asarray(positions)
                    usable = idx[np.isfinite(hits[idx])] if consumed else idx[:0]
                    peps = sorted(set(frame.iloc[idx]["peptide_seq"].dropna()))
                    rows.append({
                        "key": key, "method": method,
                        "group_id": group_labels.get(gid, gid),
                        "contact_pair": pname, "contact": cname,
                        "cutoff_angstrom": cutoff, "top_fraction": tf,
                        "brhr": float(np.nanmean(hits[idx])) if len(usable) else np.nan,
                        "gt_ranking_score": (float(np.nanmean(ref[idx]))
                                             if np.isfinite(ref[idx]).any() else np.nan),
                        "n_samples": int(len(usable)), "n_group": int(len(idx)),
                        "representative_peptide": peps[0] if peps else "",
                        "n_distinct_peptides": len(peps),
                        "accuracy": (float(np.nanmean(acc[idx]))
                                     if acc is not None and np.isfinite(acc[idx]).any()
                                     else np.nan),
                        "consumed": consumed})
    return pd.DataFrame(rows)


def append_csv(path, table):
    """Append a checkpoint's table to the single per-run BRHR csv."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return path
