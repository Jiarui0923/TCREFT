"""Offline analysis of the per-checkpoint attribution logs."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .flow import (ALPHA_REGIONS, BETA_REGIONS, REGION_SLICES, read_flow,
                   region_mass)

# The instability weight lambda; matches the reference _lifecycle instability form.
INSTAB_LAMBDA = 1.0


def _cos(a, b):
    """Row-wise cosine over slots where both rows are finite."""
    m = np.isfinite(a) & np.isfinite(b)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        mi = m[i]
        if mi.sum() < 2:
            continue
        x, y = a[i, mi], b[i, mi]
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if nx > 0 and ny > 0:
            out[i] = float(np.dot(x, y) / (nx * ny))
    return out


def _spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        mi = m[i]
        if mi.sum() < 3:
            continue
        x, y = a[i, mi], b[i, mi]
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            continue
        out[i] = float(spearmanr(x, y).correlation)
    return out


def _topk_jaccard(a, b, k):
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        ai, bi = a[i], b[i]
        fa, fb = np.where(np.isfinite(ai))[0], np.where(np.isfinite(bi))[0]
        if len(fa) < k or len(fb) < k:
            continue
        ta = set(fa[np.argsort(ai[fa])[-k:]])
        tb = set(fb[np.argsort(bi[fb])[-k:]])
        u = ta | tb
        out[i] = len(ta & tb) / len(u) if u else np.nan
    return out


def drift(att, keys):
    """Consecutive and to-final agreement, per checkpoint."""
    T = att.shape[2]
    rows = []
    final = att[:, :, -1]
    for t in range(T):
        cur = att[:, :, t]
        prev = att[:, :, t - 1] if t else None
        rows.append({
            "key": keys[t], "t": t,
            "cos_prev": np.nanmean(_cos(prev, cur)) if t else np.nan,
            "spearman_prev": np.nanmean(_spearman(prev, cur)) if t else np.nan,
            "jaccard3_prev": np.nanmean(_topk_jaccard(prev, cur, 3)) if t else np.nan,
            "jaccard5_prev": np.nanmean(_topk_jaccard(prev, cur, 5)) if t else np.nan,
            "cos_final": np.nanmean(_cos(cur, final)),
            "spearman_final": np.nanmean(_spearman(cur, final)),
            "jaccard5_final": np.nanmean(_topk_jaccard(cur, final, 5)),
        })
    return pd.DataFrame(rows)


def stability(att, ids):
    """Per-sample and per-region instability."""
    N, _, T = att.shape
    rows = []
    for i in range(N):
        a = att[i]  # [slots, T]
        fin = np.isfinite(a).all(axis=1)
        if fin.sum() < 2 or T < 2:
            continue
        v = a[fin]  # [valid, T]
        peak = np.argmax(v, axis=0)
        flips = int(np.sum(peak[1:] != peak[:-1]))
        flip_rate = flips / (T - 1)
        scale = float(np.abs(v).max()) or 1.0
        norm_var = float(np.var(v / scale))
        row = {"track_id": int(ids[i]), "argmax_flips": flips,
               "flip_rate": flip_rate, "norm_var": norm_var,
               "U": flip_rate + INSTAB_LAMBDA * norm_var}
        for r, (s, e) in REGION_SLICES.items():
            sub = a[s:e]
            sub = sub[np.isfinite(sub).all(axis=1)]
            if len(sub) < 2:
                row[f"U_{r}"] = np.nan
                continue
            pk = np.argmax(sub, axis=0)
            fr = int(np.sum(pk[1:] != pk[:-1])) / (T - 1)
            sc = float(np.abs(sub).max()) or 1.0
            row[f"U_{r}"] = fr + INSTAB_LAMBDA * float(np.var(sub / sc))
        rows.append(row)
    return pd.DataFrame(rows)


def chain_usage(att, keys):
    """Attribution mass on the alpha block vs beta block vs peptide, per checkpoint."""
    T = att.shape[2]
    rows = []
    for t in range(T):
        m = att[:, :, t]
        a = region_mass(m, ALPHA_REGIONS)
        b = region_mass(m, BETA_REGIONS)
        p = region_mass(m, ["peptide"])
        h = region_mass(m, ["MHC"])
        tot = a + b + p + h
        tot[tot == 0] = np.nan
        a3 = region_mass(m, ["CDR3a"])
        b3 = region_mass(m, ["CDR3b"])
        s3 = a3 + b3
        s3[s3 == 0] = np.nan
        rows.append({
            "key": keys[t], "t": t,
            "frac_alpha": float(np.nanmean(a / tot)),
            "frac_beta": float(np.nanmean(b / tot)),
            "frac_peptide": float(np.nanmean(p / tot)),
            "frac_mhc": float(np.nanmean(h / tot)),
            "alpha_over_beta": float(np.nanmean(a / np.where(b == 0, np.nan, b))),
            "cdr3a_share": float(np.nanmean(a3 / s3)),
            "cdr3b_share": float(np.nanmean(b3 / s3)),
        })
    return pd.DataFrame(rows)


def group_consistency(att, keys, groups):
    """Within-group vs between-group attribution agreement, per checkpoint."""
    if groups is None or len(set(groups.tolist())) < 2 or (groups < 0).all():
        return pd.DataFrame()
    T = att.shape[2]
    uniq = sorted(set(int(g) for g in groups if g >= 0))
    rng = np.random.default_rng(0)
    rows = []
    for t in range(T):
        m = att[:, :, t]
        within = []
        for g in uniq:
            idx = np.where(groups == g)[0]
            if len(idx) < 2:
                continue
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    c = _cos(m[idx[x]][None, :], m[idx[y]][None, :])[0]
                    if np.isfinite(c):
                        within.append(c)
        between = []
        for _ in range(min(2000, len(uniq) * 40)):
            g1, g2 = rng.choice(uniq, size=2, replace=False)
            i1 = rng.choice(np.where(groups == g1)[0])
            i2 = rng.choice(np.where(groups == g2)[0])
            c = _cos(m[i1][None, :], m[i2][None, :])[0]
            if np.isfinite(c):
                between.append(c)
        w = float(np.mean(within)) if within else np.nan
        b = float(np.mean(between)) if between else np.nan
        rows.append({"key": keys[t], "t": t, "within_group_cos": w,
                     "between_group_cos": b, "separation": w - b,
                     "n_within_pairs": len(within), "n_between_pairs": len(between)})
    return pd.DataFrame(rows)


def coupling(drift_df, perf_path, stab_thresh=0.98, patience=3):
    """Align drift against training performance and find the stabilisation point."""
    perf = None
    if perf_path and os.path.exists(perf_path):
        perf = pd.read_csv(perf_path).drop_duplicates(subset=["key"], keep="last")
    out = drift_df.copy()
    if perf is not None:
        out = out.merge(perf, on="key", how="left")

    stab_t = np.nan
    run = 0
    for _, r in out.iterrows():
        if np.isfinite(r.get("cos_prev", np.nan)) and r["cos_prev"] >= stab_thresh:
            run += 1
            if run >= patience and not np.isfinite(stab_t):
                stab_t = r["t"]
        else:
            run = 0
    out.attrs["stabilisation_t"] = stab_t
    return out, stab_t


def brhr_trajectory(brhr_path, top_fraction=0.25):
    """Summarise the per-checkpoint BRHR csv: does structural fidelity improve?"""
    if not brhr_path or not os.path.exists(brhr_path):
        return pd.DataFrame()
    d = pd.read_csv(brhr_path)
    d = d[d.consumed.astype(str).str.lower().isin(["true", "1"])]
    # Accept either the new schema (`brhr` plus `top_fraction`) or the legacy `brhr25`.
    brhr_col = "brhr" if "brhr" in d.columns else "brhr25"
    if "top_fraction" in d.columns:
        d = d[np.isclose(d.top_fraction, top_fraction)]
    if not len(d):
        return pd.DataFrame()
    d = d.rename(columns={brhr_col: "brhr"})
    order = {k: i for i, k in enumerate(d.key.drop_duplicates())}
    d = d.assign(_t=d.key.map(order)).sort_values("_t")
    rows = []
    for (region, contact), g in d.groupby(["region", "contact"], sort=False):
        first, last = g.iloc[0], g.iloc[-1]
        rows.append({
            "region": region, "contact": contact, "top_fraction": top_fraction,
            "brhr_first": first.brhr, "brhr_last": last.brhr,
            "brhr_delta": last.brhr - first.brhr,
            "roc_auc_first": first.roc_auc, "roc_auc_last": last.roc_auc,
            "roc_auc_delta": last.roc_auc - first.roc_auc,
            "gt_ranking_score": last.gt_ranking_score,
            "brhr_frac_of_gt_ref": (last.brhr / last.gt_ranking_score
                                    if last.gt_ranking_score else np.nan),
            "n_checkpoints": len(g),
        })
    return pd.DataFrame(rows)


def analyse(flow_dir, out_dir, perf_path=None, brhr_path=None, top_fraction=0.25):
    keys, stacks, ids, attrs = read_flow(flow_dir)
    att = stacks["attribution"]  # [N, 119, T]
    groups = stacks["group_id"][:, 0] if "group_id" in stacks else None
    os.makedirs(out_dir, exist_ok=True)

    d = drift(att, keys)
    s = stability(att, ids)
    c = chain_usage(att, keys)
    g = group_consistency(att, keys, groups)
    cp, stab_t = coupling(d, perf_path)
    bt = brhr_trajectory(brhr_path, top_fraction)

    d.to_csv(os.path.join(out_dir, "drift.csv"), index=False)
    s.to_csv(os.path.join(out_dir, "stability.csv"), index=False)
    c.to_csv(os.path.join(out_dir, "chain_usage.csv"), index=False)
    if len(g):
        g.to_csv(os.path.join(out_dir, "group_consistency.csv"), index=False)
    cp.to_csv(os.path.join(out_dir, "coupling.csv"), index=False)
    if len(bt):
        bt.to_csv(os.path.join(out_dir, "brhr_trajectory.csv"), index=False)

    method = attrs.get("method", "?")
    first, last = c.iloc[0], c.iloc[-1]
    lines = [
        f"# Interpretability tracking: {method}", "",
        f"- tracked subset: `{attrs.get('track_set', '?')}` "
        f"({att.shape[0]} samples, {att.shape[2]} checkpoints)",
        f"- CDR3 convention: {attrs.get('cdr3_convention', '?')}",
        f"- consumed regions: {attrs.get('consumed_regions', '?')}", "",
        "## Drift",
        (f"- consecutive cosine: {d.cos_prev.iloc[1]:.4f} (first step) to "
         f"{d.cos_prev.iloc[-1]:.4f} (last)" if len(d) > 1 else "- single checkpoint"),
        f"- cosine to final checkpoint at t=0: {d.cos_final.iloc[0]:.4f}",
        f"- stabilisation checkpoint (cos_prev >= 0.98 for 3 in a row): "
        f"{'never' if not np.isfinite(stab_t) else int(stab_t)}", "",
        "## Chain usage",
        f"- alpha mass {first.frac_alpha:.3f} to {last.frac_alpha:.3f}",
        f"- beta  mass {first.frac_beta:.3f} to {last.frac_beta:.3f}",
        f"- peptide mass {first.frac_peptide:.3f} to {last.frac_peptide:.3f}",
        f"- CDR3b share of CDR3 mass {first.cdr3b_share:.3f} to {last.cdr3b_share:.3f}",
    ]
    if len(g):
        lines += ["", "## Group consistency",
                  f"- within-group cosine {g.within_group_cos.iloc[0]:.4f} to "
                  f"{g.within_group_cos.iloc[-1]:.4f}",
                  f"- between-group cosine {g.between_group_cos.iloc[0]:.4f} to "
                  f"{g.between_group_cos.iloc[-1]:.4f}",
                  f"- separation {g.separation.iloc[0]:+.4f} to "
                  f"{g.separation.iloc[-1]:+.4f}"]
    if len(bt):
        lines += ["", f"## Structural fidelity (TCR-XAI, top_fraction {top_fraction})",
                  "BRHR and ROC-AUC against solved-structure contacts. `gt-ref` is what "
                  "the ground-truth ordering itself scores under the metric's own "
                  "smoothing, a reference, not a hard bound.", "",
                  "| region | contact | BRHR first to last | gt-ref | ROC-AUC first to last |",
                  "|---|---|---|---|---|"]
        for _, r in bt.iterrows():
            lines.append(
                f"| {r.region} | {r.contact} | {r.brhr_first:.4f} to "
                f"{r.brhr_last:.4f} ({r.brhr_delta:+.4f}) | {r.gt_ranking_score:.3f} | "
                f"{r.roc_auc_first:.4f} to {r.roc_auc_last:.4f} "
                f"({r.roc_auc_delta:+.4f}) |")
    if len(s):
        lines += ["", "## Stability",
                  f"- mean instability U = {s.U.mean():.4f} "
                  f"(flip rate {s.flip_rate.mean():.4f}, "
                  f"norm var {s.norm_var.mean():.4f})"]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    return {"drift": d, "stability": s, "chain_usage": c,
            "group_consistency": g, "coupling": cp, "brhr_trajectory": bt,
            "summary": "\n".join(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True, help="path to a <run>/flow directory")
    ap.add_argument("--out", default=None, help="default: <run>/trajectory")
    ap.add_argument("--perf", default=None, help="default: <run>/track_performance.csv")
    ap.add_argument("--brhr", default=None, help="default: <run>/brhr.csv")
    ap.add_argument("--top_fraction", type=float, default=0.25)
    args = ap.parse_args()

    run_dir = os.path.dirname(os.path.abspath(args.flow.rstrip("/")))
    out = args.out or os.path.join(run_dir, "trajectory")
    perf = args.perf or os.path.join(run_dir, "track_performance.csv")
    brhr_csv = args.brhr or os.path.join(run_dir, "brhr.csv")
    res = analyse(args.flow, out, perf, brhr_csv, args.top_fraction)
    print(res["summary"])
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
