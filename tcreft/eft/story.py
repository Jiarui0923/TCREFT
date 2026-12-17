"""Training-story summaries: a one-sentence account of how a model learned, plus a"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def _stabilisation_t(drift_csv, thresh=0.98, patience=3):
    if not os.path.exists(drift_csv):
        return None
    d = pd.read_csv(drift_csv)
    run = 0
    for _, r in d.iterrows():
        if np.isfinite(r.get("cos_prev", np.nan)) and r["cos_prev"] >= thresh:
            run += 1
            if run >= patience:
                return int(r["t"])
        else:
            run = 0
    return None


def _peptide_brhr(brhr_csv, contact="nearest", top_fraction=0.25):
    """First and last peptide BRHR and its gt-reference, or None."""
    if not os.path.exists(brhr_csv):
        return None
    d = pd.read_csv(brhr_csv)
    col = "brhr" if "brhr" in d.columns else "brhr25"
    d = d[(d.region == "peptide") & (d.contact == contact)]
    if "top_fraction" in d.columns:
        d = d[np.isclose(d.top_fraction, top_fraction)]
    if not len(d):
        return None
    order = {k: i for i, k in enumerate(d.key.drop_duplicates())}
    d = d.assign(_t=d.key.map(order)).sort_values("_t")
    return {"first": float(d[col].iloc[0]), "last": float(d[col].iloc[-1]),
            "gt": float(d.gt_ranking_score.iloc[-1]), "n": int(d._t.max() + 1)}


def learning_sentence(run_dir, top_fraction=0.25):
    """One plain-language sentence describing how the model's explanations developed."""
    tdir = os.path.join(run_dir, "trajectory")
    parts = os.path.normpath(run_dir).split(os.sep)
    model = parts[-5] if len(parts) >= 5 else "the model"

    stab = _stabilisation_t(os.path.join(tdir, "drift.csv"))
    bits = []
    cu_path = os.path.join(tdir, "chain_usage.csv")
    if os.path.exists(cu_path):
        cu = pd.read_csv(cu_path)
        f, l = cu.iloc[0], cu.iloc[-1]
        bits.append(f"peptide attribution mass went {f.frac_peptide:.0%} -> "
                    f"{l.frac_peptide:.0%} and the beta-chain share of CDR3 "
                    f"{f.cdr3b_share:.0%} -> {l.cdr3b_share:.0%}")
    pb = _peptide_brhr(os.path.join(run_dir, "brhr.csv"), top_fraction=top_fraction)
    if pb:
        trend = "rose" if pb["last"] >= pb["first"] else "fell"
        bits.append(f"peptide nBRHR.{int(top_fraction*100)} {trend} "
                    f"{pb['first']:.2f} -> {pb['last']:.2f} (ground-truth ceiling "
                    f"{pb['gt']:.2f})")
    stab_txt = (f"explanations stabilised at checkpoint {stab}"
                if stab is not None else "explanations did not fully stabilise")
    detail = "; ".join(bits) if bits else "attribution shifted across regions"
    n = pb["n"] if pb else "several"
    return f"Over {n} tracked checkpoints, {model}'s {stab_txt}, while {detail}."


def plot_learning_timeline(run_dir, contact="nearest", top_fraction=0.25, ax=None):
    """The learning timeline: peptide BRHR and chain-usage mass over checkpoints, with the
    stabilisation checkpoint marked (the single figure that accompanies the sentence).
    """
    import matplotlib.pyplot as plt
    tdir = os.path.join(run_dir, "trajectory")
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(9, 4))

    cu = pd.read_csv(os.path.join(tdir, "chain_usage.csv"))
    x = cu["t"].to_numpy()
    for c, lbl in [("frac_alpha", "alpha mass"), ("frac_beta", "beta mass"),
                   ("frac_peptide", "peptide mass")]:
        if c in cu:
            ax.plot(x, cu[c], marker=".", label=lbl)

    b = pd.read_csv(os.path.join(run_dir, "brhr.csv"))
    col = "brhr" if "brhr" in b.columns else "brhr25"
    b = b[(b.region == "peptide") & (b.contact == contact)]
    if "top_fraction" in b.columns:
        b = b[np.isclose(b.top_fraction, top_fraction)]
    if len(b):
        order = {k: i for i, k in enumerate(b.key.drop_duplicates())}
        b = b.assign(_t=b.key.map(order)).sort_values("_t")
        ax2 = ax.twinx()
        ax2.plot(b["_t"], b[col], color="black", marker="o", ms=3,
                 label=f"peptide nBRHR ({contact})")
        ax2.set_ylabel(f"peptide BRHR ({contact})")
        ax2.legend(loc="upper right", fontsize=8)

    stab = _stabilisation_t(os.path.join(tdir, "drift.csv"))
    if stab is not None:
        ax.axvline(stab, color="0.5", linestyle="--", linewidth=1)
        ax.text(stab, ax.get_ylim()[1] * 0.95, f" stabilised @ {stab}", fontsize=8,
                color="0.4", va="top")
    ax.set_xlabel("checkpoint"); ax.set_ylabel("attribution mass fraction")
    ax.set_title("Learning timeline"); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig
