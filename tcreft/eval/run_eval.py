"""Eval-command runner: consolidate a run's recorded metrics for recomputation."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def _shared_perf(run):
    parts = run.rstrip("/").split(os.sep)
    if len(parts) >= 5:
        model, scope, method, seed, dt = parts[-5:]
        return os.path.join(os.sep.join(parts[:-5]), model, scope, "_shared", seed, dt,
                            "performance.csv")
    return None


def run(cfg, exp):
    run_dir = cfg.resolve(exp["run"])
    out = exp.get("out") or run_dir
    os.makedirs(out, exist_ok=True)
    summary = {"run": run_dir}

    perf_csv = _shared_perf(run_dir)
    if perf_csv and os.path.exists(perf_csv):
        p = pd.read_csv(perf_csv)
        summary["performance_final"] = p.iloc[-1].to_dict()

    brhr_csv = os.path.join(run_dir, "brhr.csv")
    if os.path.exists(brhr_csv):
        b = pd.read_csv(brhr_csv)
        last_key = b["key"].drop_duplicates().iloc[-1]
        b = b[(b.key == last_key) & (b.consumed.astype(str).str.lower().isin(
            ["true", "1"]))]
        rows = []
        for (region, contact, tf), g in b.groupby(["region", "contact", "top_fraction"]):
            r = g.iloc[0]
            rows.append({"region": region,
                         "metric": "nBRHR" if contact == "nearest" else "aBRHR",
                         "top_fraction": tf, "brhr": float(r.brhr),
                         "roc_auc": float(r.roc_auc),
                         "gt_ranking_score": float(r.gt_ranking_score)})
        summary["brhr_final"] = rows

    path = os.path.join(out, "eval_summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda x: None if pd.isna(x) else float(x))
    print(f"[eval] wrote {path}")
    return summary
