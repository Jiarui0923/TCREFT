"""Plot-command runner: render the figures named in an evaluation YAML."""
from __future__ import annotations

import os

import numpy as np

from ..data.tracked import load_tracked_set
from ..eft.cluster import cluster_importance_trajectory
from ..eft.flow import REGION_SLICES, read_flow
from ..eft.struct_labels import StructLabelLabeler
from ..eval import tcrxai
from . import figures as F


def _shared_perf(run):
    parts = run.rstrip("/").split(os.sep)
    if len(parts) >= 5:
        model, scope, method, seed, dt = parts[-5:]
        return os.path.join(os.sep.join(parts[:-5]), model, scope, "_shared", seed, dt,
                            "performance.csv")
    return None


def run(cfg, exp):
    run_dir = cfg.resolve(exp["run"])
    out = exp.get("out") or os.path.join(run_dir, "figures")
    os.makedirs(out, exist_ok=True)
    flow_dir = os.path.join(run_dir, "flow")
    brhr_csv = os.path.join(run_dir, "brhr.csv")
    perf_csv = _shared_perf(run_dir)
    tracked = load_tracked_set(exp.get("tracked_set", "tcrxai"), cfg)
    region_col = {"CDR3a": "cdr3_TRA", "CDR3b": "cdr3_TRB", "peptide": "epitope"}

    made = []
    for spec in exp.get("figures", []):
        typ = spec["type"]
        path = os.path.join(out, spec.get("name", typ) + ".png")
        try:
            if typ == "brhr_change":
                fig = F.plot_brhr_change(brhr_csv, contact=spec.get("contact", "nearest"),
                                         top_fraction=spec.get("top_fraction", 0.25))
            elif typ == "attention_weights_change":
                fig = F.plot_attention_weights_change(flow_dir)
            elif typ == "performance_change":
                fig = F.plot_performance_change(perf_csv,
                                                metrics=spec.get("metrics",
                                                                 ("roc_auc", "acc_tcrxai")))
            elif typ == "contactmap_change":
                cm_dir = os.path.join(run_dir, "contactmaps")
                fig = F.plot_contactmap_change(cm_dir, spec["sample_id"],
                                               chain=spec.get("chain", "ae"))
            elif typ == "sequence_case_study":
                fig = _sequence_case_study(flow_dir, tracked, spec, region_col)
            elif typ == "cluster_importance_change":
                fig = _cluster_importance_change(flow_dir, tracked, spec, region_col, cfg)
            else:
                print(f"[plot] unknown figure type {typ!r}; skipping")
                continue
            fig.savefig(path, dpi=150, bbox_inches="tight")
            made.append(path)
            print(f"[plot] wrote {path}")
        except Exception as e:  # noqa: BLE001
            print(f"[plot] {typ} failed: {e!r}")
    return made


def _sequence_case_study(flow_dir, tracked, spec, region_col):
    keys, stacks, ids, _attrs = read_flow(flow_dir)
    region = spec.get("region", "CDR3b")
    sid = spec["sample_id"]
    row = _row_for_sample(tracked, ids, sid)
    s, t = REGION_SLICES[region]
    weights = stacks["attribution"][row, s:t, -1]
    seq = str(tracked[region_col[region]].iloc[row])
    weights = weights[:len(seq)]
    return F.plot_sequence_importance(seq, weights, title=f"{sid} {region}")


def _cluster_importance_change(flow_dir, tracked, spec, region_col, cfg):
    region = spec.get("region", "CDR3b")
    res = cluster_importance_trajectory(flow_dir, region,
                                        top_fraction=spec.get("top_fraction", 0.25),
                                        k_min=spec.get("k_min", 3),
                                        k_max=spec.get("k_max", 12))
    # Label clusters by the TCR-XAI structural interface (dominant label per cluster).
    bm = tcrxai.load_benchmark(cfg.path("tcrxai_labeled"))
    labels = StructLabelLabeler(bm, tracked).label_clusters(res, region)
    style = spec.get("style", "scatter")
    if style == "heatmap":
        return F.plot_cluster_importance_change(res["matrix"], labels)
    return F.plot_cluster_scatter_over_training(res, labels)


def _row_for_sample(tracked, ids, sample_id):
    if "sample_id" in tracked.columns:
        hit = tracked.index[tracked["sample_id"].astype(str) == str(sample_id)].tolist()
        if hit:
            return int(hit[0])
    # else treat sample_id as a track_id
    return int(np.where(ids == int(sample_id))[0][0])
