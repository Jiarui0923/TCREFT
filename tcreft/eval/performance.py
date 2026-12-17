"""Predictive-performance metrics for the binding predictors."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

MACRO = "__macro__"


def _clean(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    return y[ok], s[ok]


def roc_auc(y, s):
    """Standard ROC-AUC. NaN when only one class is present."""
    y, s = _clean(y, s)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def roc_auc_01(y, s, max_fpr=0.1):
    """Partial ROC-AUC restricted to FPR<=max_fpr, McClish-standardised to [0.5, 1]."""
    y, s = _clean(y, s)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def youden_threshold(label, score):
    """Score cutting at Youden's J, the point maximising TPR minus FPR."""
    y, s = _clean(label, score)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[int(np.argmax(tpr - fpr))])


def called_positive(scores, threshold):
    """Per-sample "called a binder" vector; NaN scores stay NaN, not False."""
    s = np.asarray(scores, dtype=float)
    out = np.full(len(s), np.nan)
    if np.isfinite(threshold):
        finite = np.isfinite(s)
        out[finite] = (s[finite] >= threshold).astype(float)
    return out


def binary_metrics(y, s, threshold):
    """Accuracy, precision, recall, F1 at `threshold`; NaN where undefined."""
    y, s = _clean(y, s)
    out = {"accuracy": float("nan"), "precision": float("nan"),
           "recall": float("nan"), "f1": float("nan")}
    if len(y) == 0 or not np.isfinite(threshold):
        return out
    pred = (s >= threshold).astype(int)
    yt = y.astype(int)
    out["accuracy"] = float(accuracy_score(yt, pred))
    out["precision"] = float(precision_score(yt, pred, zero_division=0))
    out["recall"] = float(recall_score(yt, pred, zero_division=0))
    out["f1"] = float(f1_score(yt, pred, zero_division=0))
    return out


def roc_curve_points(y, s):
    """Return a DataFrame of `(fpr, tpr, threshold)` for the ROC curve, or empty."""
    y, s = _clean(y, s)
    if len(np.unique(y)) < 2:
        return pd.DataFrame(columns=["fpr", "tpr", "threshold"])
    fpr, tpr, thr = roc_curve(y, s)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})


def per_peptide(df, label_col="label", score_col="score", peptide_col="peptide",
                threshold=None):
    """Per-peptide metrics plus a macro-average row."""
    if threshold is None:
        threshold = youden_threshold(df[label_col].values, df[score_col].values)

    rows = []
    for pep, g in df.groupby(peptide_col, sort=True):
        y = g[label_col].values
        s = g[score_col].values
        n_pos = int((np.asarray(y) == 1).sum())
        n_neg = int((np.asarray(y) == 0).sum())
        bm = binary_metrics(y, s, threshold)
        rows.append({
            "peptide": pep, "n_pos": n_pos, "n_neg": n_neg,
            "roc_auc": roc_auc(y, s), "roc_auc_fpr01": roc_auc_01(y, s),
            "accuracy": bm["accuracy"], "precision": bm["precision"],
            "recall": bm["recall"], "f1": bm["f1"], "threshold": threshold,
            "notes": "" if (n_pos and n_neg) else "single-class; AUC undefined",
        })
    out = pd.DataFrame(rows)

    scored = out[out["roc_auc"].notna()]
    metric_cols = ["roc_auc", "roc_auc_fpr01", "accuracy", "precision", "recall", "f1"]
    macro = {"peptide": MACRO, "n_pos": int(out["n_pos"].sum()),
             "n_neg": int(out["n_neg"].sum()), "threshold": threshold,
             "notes": f"macro over {len(scored)}/{len(out)} peptides"}
    for c in metric_cols:
        vals = out.loc[out[c].notna(), c] if c != "roc_auc" else scored[c]
        macro[c] = float(vals.mean()) if len(vals) else float("nan")
    return pd.concat([out, pd.DataFrame([macro])], ignore_index=True)


def macro_row(df, **kwargs):
    """The single macro-average row of `per_peptide`, as a dict."""
    m = per_peptide(df, **kwargs)
    return m[m.peptide == MACRO].iloc[0].to_dict()


def record_predictions(path, pred_df):
    """Write the prediction/ground-truth pairs to CSV so metrics can be recomputed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pred_df.to_csv(path, index=False)
    return path


def append_csv(path, row):
    """Append one row (a dict) to a CSV, writing the header on first use."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path),
                               index=False)
    return path
