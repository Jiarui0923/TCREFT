"""Figure: how different the TCR-XAI train and test splits are."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from srim_common import cmap_dist, load_release, padded_cmaps, seq_dist, seq_key

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL = os.path.join(ROOT, "TCR-XAI2", "20260908")
SPLIT = os.path.join(ROOT, "TCRXAI_split")


def main():
    split = json.load(open(os.path.join(SPLIT, "split.json")))
    train, test = split["train"], split["test"]
    bm = load_release(REAL)
    df = bm.dataframe.set_index("folder_name")

    def prep(folders):
        seqs = [seq_key(df.loc[f]) for f in folders]
        cmaps = [padded_cmaps(bm, f) for f in folders]
        X = np.stack([np.concatenate([c["CDR3a"].ravel(), c["CDR3b"].ravel()]) for c in cmaps])
        return seqs, cmaps, X

    tr_seq, tr_cm, tr_X = prep(train)
    te_seq, te_cm, te_X = prep(test)

    near_seq, near_rmsd = [], []
    for i in range(len(test)):
        near_seq.append(min(seq_dist(te_seq[i], s) for s in tr_seq))
        d = tr_X - te_X[i]
        valid = np.isfinite(d)
        cnt = valid.sum(axis=1)
        sq = np.where(valid, d * d, 0.0).sum(axis=1)
        rm = np.where(cnt > 0, np.sqrt(sq / np.maximum(cnt, 1)), np.inf)
        near_rmsd.append(float(rm.min()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.hist(near_seq, bins=25, color="#4477aa", edgecolor="white")
    ax1.axvline(float(np.median(near_seq)), color="0.2", ls="--", lw=1,
                label=f"median {np.median(near_seq):.0f}")
    ax1.set_xlabel("nearest-train CDR3+peptide Levenshtein")
    ax1.set_ylabel("test samples")
    ax1.set_title("Sequence difference")
    ax1.legend(fontsize=8, frameon=False)
    ax2.hist(near_rmsd, bins=25, color="#cc6677", edgecolor="white")
    ax2.axvline(float(np.median(near_rmsd)), color="0.2", ls="--", lw=1,
                label=f"median {np.median(near_rmsd):.2f} Å")
    ax2.set_xlabel("nearest-train CDR3-peptide contact-map RMSD (Å)")
    ax2.set_title("Contact-map difference")
    ax2.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.grid(True, ls=":", lw=0.5, alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"TCR-XAI train/test separation  (train {len(train)} / test {len(test)})",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SPLIT, f"diff_nearest.{ext}"), dpi=150, bbox_inches="tight")
    print(f"[diff] wrote {SPLIT}/diff_nearest.pdf ; median seq {np.median(near_seq):.0f}, "
          f"median rmsd {np.median(near_rmsd):.2f}", flush=True)


if __name__ == "__main__":
    main()
