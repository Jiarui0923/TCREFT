"""Figures for Explain from Training (Step 8)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from ..eft.flow import REGION_SLICES, read_flow, region_mass

_CHAIN_REGIONS = {"alpha": ["CDR1a", "CDR2a", "CDR3a"],
                  "beta": ["CDR1b", "CDR2b", "CDR3b"],
                  "peptide": ["peptide"], "MHC": ["MHC"]}


def _fig(ax=None, figsize=(8, 4)):
    import matplotlib.pyplot as plt
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize)


def plot_sequence_importance(seq, weights, ax=None, title=None):
    """Bar plot of per-residue importance along a sequence (sequence case study)."""
    fig, ax = _fig(ax, (max(4, len(seq) * 0.4), 2.5))
    w = np.asarray(weights, dtype=float)[:len(seq)]
    ax.bar(range(len(w)), w, color="#3b6ea5")
    ax.set_xticks(range(len(seq)))
    ax.set_xticklabels(list(seq))
    ax.set_ylabel("importance")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def _run_title_from_path(path, prefix, top_fraction=None):
    """`{prefix} {Model} ({Method}) on {Allele}` from a file directly in a run dir."""
    parts = os.path.normpath(path).split(os.sep)
    model = parts[-6] if len(parts) >= 6 else ""
    scope = parts[-5] if len(parts) >= 5 else ""
    method = parts[-4] if len(parts) >= 4 else ""
    head = prefix
    if top_fraction is not None:
        head = f"{prefix}@{('%g' % top_fraction).lstrip('0')}"
    return f"{head} for {_run_label(model, method, scope, srim='runs_srim' in parts)}"


# Display names for the predicted-structure training sources (runs_srim `tcrsrim_<source>` runs);
# `contactmap` is the real crystal structure and carries no tag.
_PRED_DISPLAY = {"alphafold3": "AlphaFold3", "boltz2": "Boltz-2", "openfold3": "OpenFold3",
                 "tcrmodel2": "TCRModel2", "tfold_tcr": "tFold-TCR"}


def _run_label(model, method, scope, srim=False):
    """`{Model} ({Method}) on {Allele}` - method dropped for TCR-SRIM, allele for the pan scope."""
    from ..eft.model_story import _METHOD_DISPLAY, _model_title
    s = _model_title(model, method)
    if model == "tcr-srim" and (method or "").startswith("tcrsrim_"):
        src = method[len("tcrsrim_"):]
        if src and src != "contactmap":
            s += f" ({_PRED_DISPLAY.get(src, src)})"
        elif src == "contactmap" and srim:  # runs_srim experimental-structure run
            s += " (Experimental Structures)"
    elif model != "tcr-srim":
        meth = next((disp for tok, disp in _METHOD_DISPLAY if tok in (method or "").lower()), "")
        if meth:
            s += f" ({meth})"
    if scope and scope != "pan":
        s += f" on {scope.replace('_', '*')}"
    return s


def plot_surface_condition_panels(table, run_dir="", metric="mass_per_residue",
                                  regions=("CDR3a", "CDR3b"), top_fraction=0.25):
    """Per-chain condition figure: attention/residue over training, split by binding strength."""
    import json

    import matplotlib.pyplot as plt

    d = _condition_metric_frame(table, metric, top_fraction)
    if d.empty:
        raise ValueError("no consumed rows in the condition table")
    d = d.assign(epoch=d["key"].map(_epoch_of))
    seeded = "seed" in d.columns and d["seed"].nunique() > 1
    palette = plt.get_cmap("tab10").colors

    def _leg(labels, where):
        try:
            w = json.loads(where) if where else {}
        except (ValueError, TypeError):
            w = {}
        surf = w.get("surface", {})
        strong = "min" in surf
        tag = "strong binding" if strong else "weak binding" if "max" in surf else ""
        lab = str(labels).replace("|", "+")
        return (f"{lab} ({tag})" if tag else lab), strong

    # colour encodes both label (hue) and binding strength (weak = light, strong = full), so
    # weak and strong binding are distinct colours; the map is shared across panels.
    hues = {}

    def _lighten(c, f=0.5):
        return tuple(x + (1.0 - x) * f for x in c[:3])

    def _cond_color(labelbase, strong):
        h = hues.setdefault(labelbase, palette[len(hues) % 10])
        return h if strong else _lighten(h, 0.5)

    regions = [r for r in regions if r in set(d["region"])] or sorted(set(d["region"]))
    fig, axes = plt.subplots(1, len(regions), figsize=(4.3 * len(regions), 3.7), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, region in zip(axes, regions):
        gg = d[d["region"] == region]
        for (labels, _notl, where), g in gg.groupby(["labels", "not", "where"]):
            leg, strong = _leg(labels, where)
            col = _cond_color(str(labels), strong)
            if seeded:
                agg = g.groupby("epoch")[metric].agg(["mean", "std"]).sort_index()
                x = agg.index.to_numpy()
                m = agg["mean"].to_numpy()
                s = np.nan_to_num(agg["std"].to_numpy())
                ax.plot(x, m, marker="o", ms=3, color=col, label=leg)
                ax.fill_between(x, m - s, m + s, alpha=0.18, color=col)
            else:
                g = g.sort_values("epoch")
                ax.plot(g["epoch"], g[metric], marker="o", ms=3, color=col, label=leg)
        ax.set_title(region, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(True, ls=":", lw=0.5, alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("attention weights / residue")
    if run_dir:
        parts = os.path.normpath(run_dir).split(os.sep)
        if len(parts) >= 5:
            fig.suptitle(_run_label(parts[-5], parts[-3], parts[-4]), fontsize=11)
    # one shared legend at the bottom (both panels carry the same conditions)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    return fig


def plot_brhr_change(brhr_csv, contact="nearest", top_fraction=0.25, ax=None):
    """BRHR over training (left axis) with the threshold-free ranking correlation (twin axis)."""
    import matplotlib.pyplot as plt

    d = pd.read_csv(brhr_csv)
    if "top_fraction" in d.columns:
        d = d[np.isclose(d.top_fraction, top_fraction)]
    d = d[d.contact == contact]
    order = list(d.key.drop_duplicates())
    ep = {k: _epoch_of(k) for k in order}

    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
    else:
        fig = ax.figure
    colors = {"peptide": "#1f77b4", "CDR3a": "#2ca02c", "CDR3b": "#d62728"}
    series = {}
    for region in ["peptide", "CDR3a", "CDR3b"]:
        g = d[d.region == region].copy()
        if not len(g):
            continue
        g = g.assign(_e=g.key.map(ep))
        s = g.groupby("_e")["brhr_quantile"].mean().sort_index()  # a region may span pairs
        ax.plot(s.index, s.values, marker="o", ms=3.5, lw=1.7,
                color=colors[region], label=region, zorder=3)
        series[region] = s

    # twin axis: rolling correlation of the z-scored CDR3a and CDR3b BRHR trajectories, so it
    # reads how in-sync the two chains' structural fidelity moves over training.
    ax2 = ax.twinx()
    if "CDR3a" in series and "CDR3b" in series:
        idx = series["CDR3a"].index.intersection(series["CDR3b"].index)
        za = (series["CDR3a"].reindex(idx) - series["CDR3a"].reindex(idx).mean()) / (
            series["CDR3a"].reindex(idx).std() or 1)
        zb = (series["CDR3b"].reindex(idx) - series["CDR3b"].reindex(idx).mean()) / (
            series["CDR3b"].reindex(idx).std() or 1)
        w = 5
        roll = za.rolling(w, center=True, min_periods=3).corr(zb)
        ax2.plot(roll.index, roll.values, ls="--", lw=1.7, color="0.2", zorder=2)
        ax2.axhline(0.0, color="0.75", lw=0.6, ls=":")
        ax2.set_ylim(-1.05, 1.05)
        overall = float(za.corr(zb))
        ax2.text(0.98, 0.04, f"overall r = {overall:.2f}", transform=ax2.transAxes,
                 ha="right", va="bottom", fontsize=7, color="0.2")

    tf_str = ("%g" % top_fraction).lstrip("0")
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"BRHR@{tf_str}")
    ax2.set_ylabel("Correlation (w=5)")
    ax.grid(True, axis="both", ls=":", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8,
              frameon=False)
    ax.set_title(_run_title_from_path(brhr_csv, "BRHR", top_fraction=top_fraction),
                 fontsize=10)
    fig.tight_layout()
    return fig


_METRIC_YLABEL = {"hit_rate": "hit rate", "roc_auc": "ROC-AUC",
                  "mass": "attention mass fraction",
                  "mass_per_residue": "attention mass fraction / residue"}


def _condition_legend(labels, not_labels="", where="", region=None):
    """A short human label for a condition, e.g. 'peptide: contact CDR3b, not contact MHC | HLA-A*02'."""
    import json
    bits = []
    if labels:
        bits.append(str(labels).replace("|", "+"))
    if not_labels:
        bits.append("not " + str(not_labels).replace("|", "+not "))
    text = ", ".join(bits) if bits else "(all)"
    if isinstance(where, str) and where:
        try:
            where = json.loads(where)
        except (ValueError, TypeError):
            where = {}
    if isinstance(where, dict) and where:
        text += " | " + ", ".join(f"{k}={v}" for k, v in where.items())
    return f"{region}: {text}" if region else text


def _condition_metric_frame(table, metric, top_fraction):
    """Filter a condition-BRHR table to the rows a metric plot needs, add a time axis."""
    d = table.copy()
    # A CSV round-trip turns the empty `where`/`not` (no filter, no negation) into NaN, which
    # would drop those conditions from a groupby and break an equality filter; restore to "".
    for c in ("where", "labels", "not"):
        if c in d.columns:
            d[c] = d[c].fillna("").astype(str)
    if "not" not in d.columns:  # tables written before negation existed
        d["not"] = ""
    d = d[d["consumed"] == True]  # noqa: E712 (pandas mask, not identity)
    if metric == "hit_rate":
        d = d[np.isclose(d["top_fraction"], top_fraction)]
    else:  # roc_auc and mass do not depend on the top-fraction; keep one row each
        tf0 = sorted(d["top_fraction"].unique())[0] if len(d) else top_fraction
        d = d[np.isclose(d["top_fraction"], tf0)]
    if "checkpoint_order" not in d.columns:
        order = {k: i for i, k in enumerate(d["key"].drop_duplicates())}
        d = d.assign(checkpoint_order=d["key"].map(order))
    return d


def _set_metric_axis(ax, metric):
    ax.set_ylabel(_METRIC_YLABEL.get(metric, metric))
    if metric == "mass_per_residue":
        # Per-residue mass is tiny (order 1e-3) and the conditions sit close together;
        # anchoring at 0 squashes every line into a band at the bottom and hides the
        # variation. Autoscale to the data range so the differences are legible.
        ax.margins(y=0.05)
    elif metric == "mass":
        ax.set_ylim(bottom=0)  # a mass fraction, naturally read from 0
    else:
        ax.set_ylim(0, 1.02)


def plot_condition_brhr_change(table, metric="hit_rate", top_fraction=0.25, ncols=3,
                               by="region"):
    """Condition metric over checkpoints, one line per condition."""
    import matplotlib.pyplot as plt

    d = _condition_metric_frame(table, metric, top_fraction)
    if d.empty:
        raise ValueError("no consumed rows in the condition table")
    group_cols = ["labels", "not", "where"]
    seeded = "seed" in d.columns and d["seed"].nunique() > 1

    def _plot_group(ax, g, metric, label):
        """One condition line; averages across seeds (mean +/- std band) when seeded."""
        if seeded:
            agg = g.groupby("checkpoint_order")[metric].agg(["mean", "std"]).sort_index()
            x = agg.index.to_numpy(); mean = agg["mean"].to_numpy()
            std = np.nan_to_num(agg["std"].to_numpy())
            line, = ax.plot(x, mean, marker="o", markersize=3,
                            label=f"{label} (n={g['seed'].nunique()})")
            ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=line.get_color())
        else:
            g = g.sort_values("checkpoint_order")
            ax.plot(g["checkpoint_order"], g[metric], marker="o", markersize=3, label=label)

    if by is None:
        fig, ax = _fig(figsize=(9, 5))
        for (region, labels, notl, where), g in d.groupby(["region"] + group_cols):
            _plot_group(ax, g, metric, _condition_legend(labels, notl, where, region=region))
        ax.set_xlabel("checkpoint"); _set_metric_axis(ax, metric)
        ax.set_title(f"Condition {_METRIC_YLABEL.get(metric, metric)} over training")
        ax.legend(fontsize=6, loc="best")
        fig.tight_layout()
        return fig

    regions = [r for r in ["peptide", "CDR3a", "CDR3b", "CDR1a", "CDR2a", "CDR1b", "CDR2b"]
               if r in set(d["region"])]
    n = len(regions)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, n),
                             figsize=(4.2 * min(ncols, n), 3.2 * nrows), squeeze=False)
    for i, region in enumerate(regions):
        ax = axes[i // ncols][i % ncols]
        sub = d[d["region"] == region]
        for (labels, notl, where), g in sub.groupby(group_cols):
            _plot_group(ax, g, metric, _condition_legend(labels, notl, where))
        ax.set_title(region); ax.set_xlabel("checkpoint"); _set_metric_axis(ax, metric)
        ax.legend(fontsize=6, loc="best")
    for j in range(n, nrows * min(ncols, n)):
        axes[j // ncols][j % ncols].axis("off")
    suffix = f" at top {top_fraction:g}" if metric == "hit_rate" else ""
    fig.suptitle(f"Condition {_METRIC_YLABEL.get(metric, metric)} over training{suffix}")
    fig.tight_layout()
    return fig


def plot_condition_brhr_predicted(tables_by_source, condition, metric="hit_rate",
                                  top_fraction=0.25, ax=None):
    """Overlay one condition across structure sources (crystal plus predicted releases)."""
    import json

    region = condition["region"]
    labels = "|".join(condition.get("labels") or [])
    not_labels = "|".join(condition.get("not_labels") or [])
    where = condition.get("where") or {}
    where_str = json.dumps(where, sort_keys=True) if where else ""

    fig, ax = _fig(ax)
    for source, table in tables_by_source.items():
        d = _condition_metric_frame(table, metric, top_fraction)
        g = d[(d["region"] == region) & (d["labels"] == labels)
              & (d["not"] == not_labels) & (d["where"] == where_str)]
        g = g.sort_values("checkpoint_order")
        if len(g):
            ax.plot(g["checkpoint_order"], g[metric], marker="o", markersize=3, label=source)
    ax.set_xlabel("checkpoint"); _set_metric_axis(ax, metric)
    ax.set_title(f"{_condition_legend(labels, not_labels, where, region=region)} "
                 "across structure sources")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_cluster_timeline(rows, title=""):
    """Gantt of when each residue cluster is active over training (model-level story)."""
    import matplotlib.pyplot as plt

    n = len(rows)
    if n == 0:
        raise ValueError("no clusters to plot")
    colors = plt.get_cmap("tab10").colors

    def _lighten(c, f=0.55):  # blend toward white so a child shares the parent's hue, lighter
        return tuple(x + (1.0 - x) * f for x in c)

    # Each row gets vertical room for its label: a one/two-line label keeps the tight unit pitch,
    # a taller label (e.g. a lone cluster's id + two labels) is given more so the left-margin text
    # never overlaps its neighbour. Bar thickness stays constant, so short-label rows stay tight.
    pitches = [max(1.0, len(r.get("label_lines") or [1]) * 0.5) for r in rows]
    centers, cur = [], 0.0
    for p in pitches:
        cur -= p / 2.0
        centers.append(cur)  # first row on top, descending
        cur -= p / 2.0
    total = -cur
    fig, ax = plt.subplots(figsize=(6, max(1.3, 0.34 * total + 0.4)))
    yaxt = ax.get_yaxis_transform()
    y_of = centers
    # a minimum bar width so a single-epoch covered/dominant span is still visible
    allx = [v for r in rows for v in ((r.get("covered_range") or [])
                                      + (r.get("dominant_epochs") or []))]
    min_w = max(1.0, (max(allx) - min(allx)) * 0.008) if allx else 1.0
    xs = []
    for row, r in enumerate(rows):
        y = y_of[row]
        child = int(r.get("depth", 0)) >= 1
        base = colors[int(r.get("color_cid", r["cluster_id"])) % 10]
        col = _lighten(base, 0.5) if child else base
        # bars nearly fill the row pitch (1.0) so the gaps between them stay narrow.
        bar_h, fs = (0.60, 6.5) if child else (0.86, 7.5)
        cov = r.get("covered_range") or []
        dom = sorted(r.get("dominant_epochs") or [])
        lo = cov[0] if cov else (dom[0] if dom else 0)
        hi = cov[-1] if cov else (dom[-1] if dom else 0)
        if cov:
            ax.barh(y, max(hi - lo, min_w), left=lo, height=bar_h, color=col,
                    alpha=0.28, zorder=1)  # covered span: light
            xs += [lo, hi]
        if dom:
            d0, d1 = dom[0], dom[-1]
            ax.barh(y, max(d1 - d0, min_w), left=d0, height=bar_h, color=col,
                    alpha=0.9, zorder=2)  # dominant span: a darker segment of the same bar
            # the dominant start/end epoch on the bar: outside the dark block on the light bar
            # when there is room, otherwise inside it in white.
            fnum, pad = (5 if child else 5.5), min_w * 0.6
            if d0 - pad > lo:
                ax.text(d0 - pad, y, f"{d0}", ha="right", va="center", fontsize=fnum,
                        color="0.2", zorder=4)
            else:
                ax.text(d0 + pad, y, f"{d0}", ha="left", va="center", fontsize=fnum,
                        color="white", zorder=4)
            if d1 != d0:
                if d1 + pad < hi:
                    ax.text(d1 + pad, y, f"{d1}", ha="left", va="center", fontsize=fnum,
                            color="0.2", zorder=4)
                else:
                    ax.text(d1 - pad, y, f"{d1}", ha="right", va="center", fontsize=fnum,
                            color="white", zorder=4)
            xs += [d0, d1]
        lines = list(r.get("label_lines") or [f"C{r['cluster_id']}"])
        if child:  # indent under the parent with a tree branch glyph
            lines = ["└─ " + lines[0]] + ["   " + t for t in lines[1:]]
        ax.text(-0.02, y, "\n".join(lines), transform=yaxt, ha="right", va="center",
                fontsize=fs, color="0.35" if child else "black", linespacing=0.9)

    # Tree lines: a light vertical spine from each parent down to its last child, with a short
    # branch to every child, drawn in the margin between the labels and the bars.
    row_depth = [int(r.get("depth", 0)) for r in rows]
    for row in range(n):
        if row_depth[row] != 0:
            continue
        kids = []
        j = row + 1
        while j < n and row_depth[j] == 1:
            kids.append(j)
            j += 1
        if not kids:
            continue
        x_v, x_b = -0.016, -0.004  # vertical spine and branch end (axes fraction)
        ax.plot([x_v, x_v], [y_of[row], y_of[kids[-1]]], transform=yaxt, color="0.7",
                linewidth=0.8, zorder=0, clip_on=False)
        for k in kids:
            ax.plot([x_v, x_b], [y_of[k], y_of[k]], transform=yaxt, color="0.7",
                    linewidth=0.8, zorder=0, clip_on=False)

    ax.set_yticks([])
    ax.set_ylim(centers[-1] - pitches[-1] / 2 - 0.15, centers[0] + pitches[0] / 2 + 0.15)
    if xs:
        pad = max(1, (max(xs) - min(xs)) * 0.04)
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_xlabel("epoch")
    ax.set_title(title)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_attention_weights_change(flow_dir, ax=None):
    """Mean attribution mass per chain over checkpoints (chain usage)."""
    keys, stacks, _ids, _attrs = read_flow(flow_dir)
    att = stacks["attribution"]  # [N, 119, T]
    fig, ax = _fig(ax)
    T = att.shape[2]
    for name, regs in _CHAIN_REGIONS.items():
        vals = []
        for t in range(T):
            m = att[:, :, t]
            tot = sum(region_mass(m, [r]) for r in
                      ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b",
                       "MHC"])
            tot[tot == 0] = np.nan
            vals.append(float(np.nanmean(region_mass(m, regs) / tot)))
        ax.plot(range(T), vals, marker="o", label=name)
    ax.set_xlabel("checkpoint"); ax.set_ylabel("attribution mass fraction")
    ax.set_title("Chain usage over training"); ax.legend()
    fig.tight_layout()
    return fig


def plot_performance_change(performance_csv, metrics=("roc_auc", "acc_tcrxai"), ax=None):
    """Predictive-performance metrics over checkpoints."""
    d = pd.read_csv(performance_csv)
    xcol = "epoch" if "epoch" in d.columns else None
    x = d[xcol] if xcol else range(len(d))
    fig, ax = _fig(ax)
    for m in metrics:
        if m in d.columns:
            ax.plot(x, d[m], marker="o", label=m)
    ax.set_xlabel(xcol or "checkpoint"); ax.set_ylabel("metric")
    ax.set_title("Performance over training"); ax.legend()
    fig.tight_layout()
    return fig


def plot_contactmap_change(contactmaps_dir, sample_id, chain="ae", keys=None, ncols=5):
    """TCR-SRIM: how a sample's averaged contact map changes across checkpoints (subplots)."""
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(contactmaps_dir, "*.npz")))
    if keys is not None:
        files = [f for f in files if os.path.basename(f)[:-4] in keys]
    maps = []
    for f in files:
        z = np.load(f)
        k = f"{sample_id}__{chain}"
        if k in z:
            maps.append((os.path.basename(f)[:-4], z[k]))
    if not maps:
        raise ValueError(f"no contact maps for sample {sample_id!r} in {contactmaps_dir}")
    n = len(maps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, n), figsize=(3 * min(ncols, n), 3 * nrows),
                             squeeze=False)
    vmax = max(float(np.nanmax(m)) for _, m in maps) or 1.0
    for i, (key, m) in enumerate(maps):
        ax = axes[i // ncols][i % ncols]
        ax.imshow(m, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(key, fontsize=8)
        ax.set_xlabel("epitope"); ax.set_ylabel("CDR3")
    for j in range(n, nrows * min(ncols, n)):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"Contact map over training: {sample_id} ({chain})")
    fig.tight_layout()
    return fig


def _zscore_map(m):
    """Z-score a contact map over its finite entries; a flat map returns all-zeros."""
    finite = np.isfinite(m)
    if not finite.any():
        return m
    vals = m[finite]
    sd = vals.std()
    out = np.full_like(m, np.nan, dtype=float)
    out[finite] = (vals - vals.mean()) / sd if sd > 0 else 0.0
    return out


def _pad_topleft(m, shape):
    """Place a map at the top-left of a NaN grid of `shape` (residue-0 aligned)."""
    out = np.full(shape, np.nan, dtype=float)
    r, c = min(m.shape[0], shape[0]), min(m.shape[1], shape[1])
    out[:r, :c] = m[:r, :c]
    return out


def plot_contactmap_average_change(contactmaps_dir, chain="ae", zscore=False, keys=None,
                                   ncols=5):
    """TCR-SRIM: the contact map averaged over ALL samples, per checkpoint (subplots)."""
    import matplotlib.pyplot as plt

    files = sorted(glob.glob(os.path.join(contactmaps_dir, "*.npz")))
    if keys is not None:
        files = [f for f in files if os.path.basename(f)[:-4] in keys]
    suffix = f"__{chain}"

    # first pass: the common grid size across every sample and checkpoint for this chain
    per_ckpt, max_r, max_c = [], 0, 0
    for f in files:
        z = np.load(f)
        maps = [z[k] for k in z.files if k.endswith(suffix)]
        if not maps:
            continue
        max_r = max(max_r, max(m.shape[0] for m in maps))
        max_c = max(max_c, max(m.shape[1] for m in maps))
        per_ckpt.append((os.path.basename(f)[:-4], maps))
    if not per_ckpt:
        raise ValueError(f"no '{chain}' contact maps in {contactmaps_dir}")
    shape = (max_r, max_c)

    averaged = []
    for key, maps in per_ckpt:
        stack = [_pad_topleft(_zscore_map(m) if zscore else m.astype(float), shape)
                 for m in maps]
        with np.errstate(invalid="ignore"):
            averaged.append((key, np.nanmean(np.stack(stack), axis=0)))

    n = len(averaged)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, n), figsize=(3 * min(ncols, n), 3 * nrows),
                             squeeze=False)
    finite = np.concatenate([a[np.isfinite(a)].ravel() for _, a in averaged])
    if zscore:
        lim = float(np.nanmax(np.abs(finite))) or 1.0
        vmin, vmax, cmap = -lim, lim, "coolwarm"
    else:
        vmin, vmax, cmap = 0.0, (float(np.nanmax(finite)) or 1.0), "viridis"
    for i, (key, a) in enumerate(averaged):
        ax = axes[i // ncols][i % ncols]
        ax.imshow(a, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(key, fontsize=8)
        ax.set_xlabel("epitope"); ax.set_ylabel("CDR3")
    for j in range(n, nrows * min(ncols, n)):
        axes[j // ncols][j % ncols].axis("off")
    norm = "z-scored" if zscore else "raw"
    fig.suptitle(f"Averaged contact map over training ({chain}, {norm}, "
                 f"n={len(per_ckpt[0][1])} samples)")
    fig.tight_layout()
    return fig


def plot_cluster_importance_change(per_checkpoint, cluster_labels, ax=None):
    """Cluster importance over training as a heatmap (Step 8 signature figure)."""
    import matplotlib.pyplot as plt
    arr = np.asarray(per_checkpoint, dtype=float)
    fig, ax = _fig(ax, (max(6, arr.shape[1] * 0.6), max(3, arr.shape[0] * 0.5)))
    im = ax.imshow(arr, aspect="auto", cmap="magma")
    ax.set_xlabel("checkpoint"); ax.set_ylabel("cluster")
    ax.set_yticks(range(arr.shape[0]))
    ax.set_yticklabels([f"{cid}: {cluster_labels.get(cid, {}).get('representative', '')}"
                        f" {cluster_labels.get(cid, {}).get('label', '')}"
                        for cid in range(arr.shape[0])], fontsize=8)
    fig.colorbar(im, ax=ax, label="mean importance")
    ax.set_title("Cluster importance over training")
    fig.tight_layout()
    return fig


def plot_cluster_scatter_over_training(cluster_result, cluster_info, ncols=6,
                                       max_panels=None, random_state=0):
    """Per-checkpoint scatter of the clustered residues (Step 8 signature figure)."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    traj = np.asarray(cluster_result["traj"], dtype=float)   # [n_residues, T]
    labels = np.asarray(cluster_result["labels"], dtype=int)  # [n_residues]
    keys = cluster_result["keys"]
    if traj.shape[0] < 2:
        raise ValueError("need at least 2 clustered residues to scatter")

    coords = PCA(n_components=2, random_state=random_state).fit_transform(
        (traj - traj.mean(0)) / (traj.std(0) + 1e-9))
    T = traj.shape[1]
    panels = (list(range(T)) if not max_panels or T <= max_panels
              else list(np.linspace(0, T - 1, max_panels).astype(int)))
    npan = len(panels)
    ncols = min(ncols, npan)
    nrows = int(np.ceil(npan / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.7 * ncols, 2.7 * nrows),
                             squeeze=False)
    uniq = sorted(set(labels.tolist()))
    # A distinct marker per cluster (shape encodes cluster; colour encodes importance).
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
    marker = {c: markers[i % len(markers)] for i, c in enumerate(uniq)}
    vmin, vmax = float(np.nanmin(traj)), float(np.nanmax(traj)) or 1.0
    xpad = (coords[:, 0].max() - coords[:, 0].min()) * 0.08 + 1e-6
    ypad = (coords[:, 1].max() - coords[:, 1].min()) * 0.08 + 1e-6

    sc = None
    for p, t in enumerate(panels):
        ax = axes.flat[p]
        for c in uniq:
            m = labels == c
            sc = ax.scatter(coords[m, 0], coords[m, 1], c=traj[m, t], cmap="magma",
                            vmin=vmin, vmax=vmax, s=34, marker=marker[c],
                            edgecolors="0.35", linewidths=0.4)
        for c in uniq:
            pts = coords[labels == c]
            if len(pts):
                cx, cy = pts.mean(0)
                ax.annotate(str(c), (cx, cy), fontsize=7, ha="center", va="center",
                            color="black",
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                      edgecolor="0.5", linewidth=0.5, alpha=0.9))
        ax.set_title(str(keys[t]), fontsize=7)
        ax.set_xlim(coords[:, 0].min() - xpad, coords[:, 0].max() + xpad)
        ax.set_ylim(coords[:, 1].min() - ypad, coords[:, 1].max() + ypad)
        ax.set_xticks([])
        ax.set_yticks([])
    for j in range(npan, nrows * ncols):
        axes.flat[j].axis("off")

    # Legend mapping each marker to its cluster id, representative motif, and InterPLM label.
    from matplotlib.lines import Line2D
    handles = []
    for c in uniq:
        info = cluster_info.get(c, {})
        tag = f"{c}: {info.get('representative', '')} {info.get('label', '')}".strip()
        handles.append(Line2D([0], [0], marker=marker[c], color="0.35", linestyle="none",
                              markerfacecolor="0.7", markersize=7, label=tag))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(uniq), 5),
               fontsize=7, frameon=True, title="clusters (marker)")
    if sc is not None:
        fig.colorbar(sc, ax=axes.ravel().tolist(), label="importance", shrink=0.6)
    fig.suptitle("Cluster scatter over training "
                 "(marker = cluster, colour = importance)")
    return fig


_REGION_COL = {"peptide": "epitope", "CDR1a": "CDR1a", "CDR2a": "CDR2a",
               "CDR3a": "cdr3_TRA", "CDR1b": "CDR1b", "CDR2b": "CDR2b",
               "CDR3b": "cdr3_TRB"}
_REGION_ORDER = ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"]


def _resolve_sample(tracked, ids, sample_id):
    """Return (flow_row, tracked_row) for a sample id or track id."""
    trow = None
    if "sample_id" in tracked.columns:
        hit = tracked.index[tracked["sample_id"].astype(str) == str(sample_id)].tolist()
        if hit:
            trow = int(hit[0])
    if trow is None:
        trow = int(tracked.index[tracked["track_id"].astype(int) == int(sample_id)][0])
    tid = int(tracked["track_id"].iloc[trow])
    frow = int(np.where(np.asarray(ids) == tid)[0][0])
    return frow, trow


def plot_sample_explanation(flow_dir, tracked, sample_id):
    """Sample-level explanation: how one complex's per-residue importance evolves."""
    import matplotlib.pyplot as plt

    keys, stacks, ids, _attrs = read_flow(flow_dir)
    frow, trow = _resolve_sample(tracked, ids, sample_id)
    att = stacks["attribution"][frow]  # [119, T]
    rows, ylabels, seps = [], [], []
    for region in _REGION_ORDER:
        s, e = REGION_SLICES[region]
        seq = str(tracked[_REGION_COL[region]].iloc[trow])
        block = att[s:e]
        if not np.isfinite(block).any() or not seq:
            continue
        seps.append(len(rows))
        for p in range(min(len(seq), e - s)):
            if np.isfinite(block[p]).any():
                rows.append(block[p])
                ylabels.append(f"{region}:{p + 1}{seq[p]}")
    if not rows:
        raise ValueError(f"no consumed residues for sample {sample_id!r}")
    mat = np.vstack(rows)

    fig, ax = plt.subplots(figsize=(max(6, mat.shape[1] * 0.25),
                                    max(3, len(rows) * 0.22)))
    im = ax.imshow(mat, aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=6)
    step = max(1, len(keys) // 12)
    ax.set_xticks(range(0, len(keys), step))
    ax.set_xticklabels([keys[i] for i in range(0, len(keys), step)], rotation=90,
                       fontsize=6)
    for sp in seps[1:]:
        ax.axhline(sp - 0.5, color="white", linewidth=0.6)
    pep = str(tracked[_REGION_COL["peptide"]].iloc[trow])
    ax.set_title(f"Sample explanation: {sample_id} (peptide {pep})")
    fig.colorbar(im, ax=ax, label="importance", shrink=0.7)
    fig.tight_layout()
    return fig


def _epoch_of(key):
    """The epoch number in a checkpoint key (last run of digits), else 0."""
    import re
    m = re.findall(r"\d+", str(key))
    return int(m[-1]) if m else 0


def _select_change_indices(att, n_changepoints):
    """Checkpoint indices where this sample's attribution reorganizes most."""
    from ..eft.trajectory import _cos
    T = att.shape[1]
    drift = np.zeros(T)
    for t in range(1, T):
        c = _cos(att[:, t - 1][None, :], att[:, t][None, :])[0]
        drift[t] = 1.0 - (c if np.isfinite(c) else 1.0)
    inner = [t for t in np.argsort(drift)[::-1] if 0 < t < T - 1][:n_changepoints]
    return sorted(set([0, T - 1] + list(inner)))


def change_epoch_keys(flow_dir, tracked, sample_id, n_changepoints=6):
    """The checkpoint keys of a sample's significant-change epochs (for score recomputation)."""
    keys, stacks, ids, _attrs = read_flow(flow_dir)
    frow, _trow = _resolve_sample(tracked, ids, sample_id)
    sel = _select_change_indices(stacks["attribution"][frow], n_changepoints)
    return [keys[t] for t in sel]


def plot_sample_case_study(flow_dir, tracked, bm, sample_id, scores_by_key=None,
                           n_changepoints=6, delta_eps=None, title=""):
    """How one complex's explanation reorganizes at its significant-change epochs."""
    import json

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from ..eft.struct_labels import StructLabelLabeler

    keys, stacks, ids, attrs = read_flow(flow_dir)
    frow, trow = _resolve_sample(tracked, ids, sample_id)
    att = stacks["attribution"][frow]  # [119, T]
    try:
        consumed = json.loads(attrs.get("consumed_regions", "[]"))
    except Exception:  # noqa: BLE001
        consumed = []

    # significant-change checkpoints (EfT drift): the largest per-transition reorganization,
    # always with the first and final; sorted by epoch.
    sel = _select_change_indices(att, n_changepoints)

    # consumed residues, grouped by region (peptide, CDR3a, CDR3b, then the MHC token)
    order = [r for r in ["peptide", "CDR3a", "CDR3b"] if r in consumed]
    if "MHC" in consumed:
        order.append("MHC")
    residues, group_start = [], {}
    for region in order:
        s, e = REGION_SLICES[region]
        if region == "MHC":
            if np.isfinite(att[s]).any():
                group_start[len(residues)] = region
                residues.append((region, 0, "", s))
            continue
        seq = str(tracked[_REGION_COL[region]].iloc[trow])
        started = False
        for p in range(min(len(seq), e - s)):
            if np.isfinite(att[s + p]).any():
                if not started:
                    group_start[len(residues)] = region
                    started = True
                residues.append((region, p, seq[p], s + p))
    if not residues:
        raise ValueError(f"no consumed residues for sample {sample_id!r}")
    nres, ncol = len(residues), len(sel)

    # per-column, per-residue change in importance vs the previous shown checkpoint
    imp = np.array([[att[slot, t] for _, _, _, slot in residues] for t in sel])  # [ncol, nres]
    imp = np.nan_to_num(imp)
    delta = np.zeros_like(imp)
    delta[1:] = imp[1:] - imp[:-1]
    vmax = float(np.max(np.abs(delta))) or 1.0
    eps = delta_eps if delta_eps is not None else 0.03 * vmax

    labeler = StructLabelLabeler(bm, tracked)
    green, red, grey = (0.15, 0.55, 0.2), (0.75, 0.18, 0.18), (0.72, 0.72, 0.72)

    fig, ax = plt.subplots(figsize=(max(6.5, ncol * 1.05 + 3.2), max(3.5, nres * 0.30 + 1.6)))
    for ci in range(ncol):
        for ri, (region, pos, aa, _slot) in enumerate(residues):
            y = nres - 1 - ri
            d = delta[ci, ri]
            if ci == 0 or abs(d) <= eps:
                col, a = grey, (0.35 if ci == 0 else 0.25)
            else:
                col = green if d > 0 else red
                a = float(np.clip(abs(d) / vmax, 0.3, 1.0))
            ax.add_patch(Rectangle((ci - 0.46, y - 0.46), 0.92, 0.92, facecolor=col,
                                   alpha=a, edgecolor="white", linewidth=0.4))
            if aa:
                ax.text(ci, y, aa, ha="center", va="center", fontsize=6.5,
                        color="black" if a < 0.6 else "white")

    # residue identities on the left; region separators + names
    ylabels = [f"{r}:{p + 1}{aa}" if aa else "MHC" for (r, p, aa, _s) in residues]
    ax.set_yticks([nres - 1 - ri for ri in range(nres)])
    ax.set_yticklabels(ylabels, fontsize=6)
    for ri, region in group_start.items():
        if ri > 0:
            ax.axhline(nres - 1 - ri + 0.5, color="0.4", linewidth=0.6)

    # structural labels with a leader line, at the right margin
    xr = ncol - 0.5
    for ri, (region, pos, aa, _slot) in enumerate(residues):
        if region == "MHC":
            continue
        lab = labeler.residue_primary_label(str(tracked["sample_id"].iloc[trow]), region, pos)
        if lab:
            y = nres - 1 - ri
            ax.plot([ncol - 1 + 0.46, xr + 0.15], [y, y], color="0.6", linewidth=0.5)
            ax.text(xr + 0.22, y, lab, ha="left", va="center", fontsize=5.5, color="0.25")

    # x-axis: one column per significant-change epoch, with score and bracketed delta beneath
    scores_by_key = scores_by_key or {}
    prev = None
    xticklab = []
    for ci, t in enumerate(sel):
        xticklab.append("init" if str(keys[t]).startswith("init") else f"ep {_epoch_of(keys[t])}")
        sc = scores_by_key.get(keys[t], {}).get(str(sample_id))
        if sc is None:
            continue
        line = f"{sc:.2f}"
        ax.text(ci, -0.9, line, ha="center", va="top", fontsize=7, color="0.1")
        if prev is not None:
            dd = sc - prev
            ax.text(ci, -1.7, f"({'+' if dd >= 0 else '−'}{abs(dd):.2f})",
                    ha="center", va="top", fontsize=7,
                    color=green if dd >= 0 else red, fontweight="bold")
        prev = sc
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(xticklab, fontsize=7)
    ax.set_xlim(-0.6, xr + 3.2)
    ax.set_ylim(-2.3, nres - 0.3)
    ax.set_xlabel("epoch (significant-change checkpoints)")
    if scores_by_key:
        ax.text(-0.6, -0.9, "score", ha="right", va="top", fontsize=6.5, color="0.4")
        ax.text(-0.6, -1.7, "Δ", ha="right", va="top", fontsize=6.5, color="0.4")
    ax.set_title(title or f"Case study: {sample_id}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_sample_case_study_structure(flow_dir, tracked, bm, sample_id, scores_by_key=None,
                                     n_changepoints=6, delta_eps=None, cache_dir=None,
                                     structure_dir=None, ncols=4, title=""):
    """The sample case study on the real 3-D structure, one panel per significant-change epoch."""
    import importlib
    import json

    import matplotlib.pyplot as plt

    from ..eft.struct_labels import StructLabelLabeler

    pl = importlib.import_module("tcrxai_benchmark.plotting")  # avoids the lazy-loader recursion

    keys, stacks, ids, _attrs = read_flow(flow_dir)
    frow, trow = _resolve_sample(tracked, ids, sample_id)
    att = stacks["attribution"][frow]  # [119, T]
    sel = _select_change_indices(att, n_changepoints)
    sid = str(tracked["sample_id"].iloc[trow])
    row = bm[sid]

    # Cα coordinates and the aligned importance slice for each consumed region
    region_line = {"peptide": "0.25", "CDR3a": "#1f77b4", "CDR3b": "#ff7f0e"}
    coords, span = {}, {}
    for region in ["peptide", "CDR3a", "CDR3b"]:
        partner = "CDR3a" if region == "peptide" else "peptide"
        ra, rb = (partner, region) if region == "peptide" else (region, partner)
        axis = "cols" if region == rb else "rows"
        try:
            c = pl.region_backbone(bm, sid, region, ra, rb, axis, cache_dir=cache_dir,
                                   structure_dir=structure_dir)
        except Exception:  # noqa: BLE001
            c = None
        if c is None:
            continue
        s, _e = REGION_SLICES[region]
        coords[region] = np.asarray(c, dtype=float)
        span[region] = (s, len(c))
    if not coords:
        raise ValueError(f"no backbone coordinates for sample {sample_id!r} "
                         "(structure fetch failed and no structure_dir given)")

    # per-region importance change at each shown checkpoint vs the previous shown one
    deltas = {}  # region -> [ncol, L]
    for region, (s, L) in span.items():
        cur = np.array([np.nan_to_num(att[s:s + L, t]) for t in sel])
        d = np.zeros_like(cur)
        d[1:] = cur[1:] - cur[:-1]
        deltas[region] = d
    vmax = max((float(np.max(np.abs(d))) for d in deltas.values()), default=1.0) or 1.0
    eps = delta_eps if delta_eps is not None else 0.03 * vmax
    green, red, grey = (0.15, 0.55, 0.2), (0.75, 0.18, 0.18), (0.72, 0.72, 0.72)

    allc = np.vstack(list(coords.values()))
    lims = [(allc[:, i].min(), allc[:, i].max()) for i in range(3)]
    labeler = StructLabelLabeler(bm, tracked)

    n = len(sel)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    fig = plt.figure(figsize=(ncols * 3.3, nrows * 3.3 + 0.6))
    scores_by_key = scores_by_key or {}
    prev_sc = None
    for ci, t in enumerate(sel):
        ax = fig.add_subplot(nrows, ncols, ci + 1, projection="3d")
        for region, c in coords.items():
            ax.plot(c[:, 0], c[:, 1], c[:, 2], color=region_line[region], lw=1.1,
                    alpha=0.55, zorder=1)
            d = deltas[region][ci]
            cols, sizes = [], []
            for v in d:
                if ci == 0 or abs(v) <= eps:
                    cols.append(grey + (0.35 if ci == 0 else 0.3,))
                else:
                    cols.append((green if v > 0 else red) + (float(np.clip(abs(v) / vmax,
                                                                           0.35, 1.0)),))
                sizes.append(28 + 90 * float(np.clip(abs(v) / vmax, 0.0, 1.0)))
            ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=cols, s=sizes, edgecolors="0.3",
                       linewidths=0.3, depthshade=False, zorder=2)
        # annotate each distinct structural label once, on the baseline panel, to avoid a
        # pile-up (e.g. every peptide residue reads "contact MHC")
        if ci == 0:
            seen = set()
            for region, (s, L) in span.items():
                for p in range(L):
                    lab = labeler.residue_primary_label(sid, region, p)
                    if lab and lab not in seen:
                        seen.add(lab)
                        x, y, z = coords[region][p]
                        ax.text(x, y, z, lab, fontsize=5, color="0.3", zorder=5)
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_ticklabels([])
        ax.view_init(elev=18, azim=-62)
        ep = "init" if str(keys[t]).startswith("init") else f"ep {_epoch_of(keys[t])}"
        sc = scores_by_key.get(keys[t], {}).get(sid)
        head = ep if sc is None else f"{ep}   {sc:.1f}"
        ax.set_title(head, fontsize=8, pad=0)
        if sc is not None and prev_sc is not None:
            dd = sc - prev_sc
            ax.text2D(0.5, -0.02, f"({'+' if dd >= 0 else '−'}{abs(dd):.1f})",
                      transform=ax.transAxes, ha="center", va="top", fontsize=8,
                      color=green if dd >= 0 else red, fontweight="bold")
        if sc is not None:
            prev_sc = sc

    handles = [plt.Line2D([0], [0], color=region_line[r], lw=2, label=r) for r in coords]
    handles += [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=green,
                           label="importance up", markersize=7),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=red,
                           label="importance down", markersize=7)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7,
               frameon=False)
    fig.suptitle(title or f"Case study (structure): {sid}", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def render_structure_case_study(cfg, sample_id, importance_by_region, out_path=None):
    """Render per-residue importance on the solved structure via the benchmark toolkit."""
    from ..eval.tcrxai import _add_path
    _add_path(cfg.path("tcrxai"))
    from tcrxai_benchmark import plotting
    fn = getattr(plotting, "plot_case_study", None) or getattr(plotting, "plot_importance")
    fig = fn(sample_id, importance_by_region)
    if out_path and fig is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


# ------------------------------------------------------------- seed aggregation

def find_case_runs(cfg, model, scope, method):
    """The newest run dir per seed for a case: {seed: run_dir}. Reused by intfig.ipynb."""
    base = os.path.join(cfg.path("runs"), model, scope, method)
    out = {}
    for seed_dir in sorted(glob.glob(os.path.join(base, "*"))):
        dts = sorted(glob.glob(os.path.join(seed_dir, "*")))
        if dts:
            out[os.path.basename(seed_dir)] = dts[-1]
    return out


def shared_dir_of(run_dir):
    """The `_shared/{seed}/{dt}` dir matching a method run dir (holds performance.csv)."""
    parts = os.path.normpath(run_dir).split(os.sep)
    if len(parts) < 5:
        return None
    model, scope, _method, seed, dt = parts[-5:]
    return os.path.join(os.sep.join(parts[:-5]), model, scope, "_shared", seed, dt)


def _seed_band(ax, series_list, label):
    """Plot mean +/- std across a list of pandas Series indexed by checkpoint order."""
    if not series_list:
        return
    M = pd.concat(series_list, axis=1)
    x = M.index.to_numpy()
    mean = M.mean(axis=1).to_numpy()
    std = M.std(axis=1).to_numpy()
    line, = ax.plot(x, mean, marker="o", ms=3, label=f"{label} (n={M.shape[1]})")
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=line.get_color())


def plot_brhr_change_seeds(brhr_csvs, contact="nearest", top_fraction=0.25, ax=None):
    """BRHR over checkpoints averaged across seeds (mean +/- std band), one line per chain."""
    fig, ax = _fig(ax)
    for region in ["peptide", "ALPHA", "BETA"]:
        series = []
        for csv in brhr_csvs:
            if not os.path.exists(csv):
                continue
            d = pd.read_csv(csv)
            if "top_fraction" in d.columns:
                d = d[np.isclose(d.top_fraction, top_fraction)]
            d = d[(d.contact == contact) & (d.region == region)]
            if not len(d):
                continue
            order = {k: i for i, k in enumerate(d.key.drop_duplicates())}
            d = d.assign(_t=d.key.map(order)).sort_values("_t")
            series.append(d.set_index("_t")["brhr_quantile"])
        _seed_band(ax, series, region)
    ax.set_xlabel("checkpoint"); ax.set_ylabel(f"BRHR ({contact})")
    ax.set_title("Structural fidelity over training (seed-averaged)"); ax.legend()
    fig.tight_layout()
    return fig


def plot_performance_change_seeds(perf_csvs, metrics=("roc_auc", "acc_tcrxai"), ax=None):
    """Predictive performance over checkpoints averaged across seeds (mean +/- std band)."""
    fig, ax = _fig(ax)
    for m in metrics:
        series = []
        for csv in perf_csvs:
            if not os.path.exists(csv):
                continue
            d = pd.read_csv(csv)
            if m not in d.columns:
                continue
            d = d.reset_index(drop=True)
            series.append(pd.Series(d[m].to_numpy(), index=range(len(d))))
        _seed_band(ax, series, m)
    ax.set_xlabel("checkpoint"); ax.set_ylabel("metric")
    ax.set_title("Performance over training (seed-averaged)"); ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------- external benchmarks

def plot_benchmark_performance(table, metric="roc_auc", ax=None):
    """Predictive performance on external benchmarks: grouped bars per model per benchmark."""
    import matplotlib.pyplot as plt

    d = table.dropna(subset=[metric])
    if d.empty:
        raise ValueError(f"no finite {metric} in the benchmark table")
    benches = sorted(d["benchmark"].unique())
    models = sorted(d["model"].unique())
    fig, ax = _fig(ax, (1.7 * len(benches) + 3, 4))
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(benches))
    for mi, model in enumerate(models):
        means, errs = [], []
        for b in benches:
            v = d[(d.model == model) & (d.benchmark == b)][metric]
            means.append(float(v.mean()) if len(v) else np.nan)
            errs.append(float(v.std()) if len(v) > 1 else 0.0)
        ax.bar(x + mi * width, means, width, yerr=errs, capsize=3, label=model)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(benches)
    ax.set_ylabel(metric); ax.set_ylim(0, 1.02)
    ax.axhline(0.5, ls="--", color="0.6", lw=1)
    ax.set_title(f"External-benchmark performance ({metric})"); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_condition_area(table, metric="area_per_residue", ax=None):
    """Buried contact surface area per condition (a bar each), from `evaluate_conditions_area`."""
    import json as _json

    d = table.dropna(subset=[metric]).reset_index(drop=True)
    if d.empty:
        raise ValueError(f"no finite {metric} in the area table")
    names = []
    for _, r in d.iterrows():
        where = r.get("where", "")
        base = _condition_legend(r.get("labels", ""), r.get("not", ""), where,
                                 region=r.get("region"))
        names.append(f"{base}  ->  {r.get('partners', '')}")
    fig, ax = _fig(ax, (max(6, 1.1 * len(d) + 3), 4))
    colors = plt_cmap_colors(len(d))
    ax.bar(range(len(d)), d[metric].to_numpy(), color=colors)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ylab = "buried area / residue (Å²)" if metric == "area_per_residue" else "buried area (Å²)"
    ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
    ax.set_title("Contact surface area by condition")
    fig.tight_layout()
    return fig


def plt_cmap_colors(n):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def plot_label_timeline(labels, epochs, shares, threshold=0.0, top_k=1, title=""):
    """Label timeline (horizontal): the top-`top_k` structural label(s) per checkpoint."""
    shares = np.asarray(shares, dtype=float)
    if not shares.size:
        raise ValueError("no labels to plot")
    # decide, per epoch, which labels to draw: the top_k above threshold
    draw = np.zeros_like(shares, dtype=bool)
    for t in range(shares.shape[1]):
        col = shares[:, t]
        ranked = [i for i in np.argsort(col)[::-1] if col[i] >= threshold]
        if top_k is not None:
            ranked = ranked[:top_k]
        draw[ranked, t] = True
    keep = [i for i in range(len(labels)) if draw[i].any()]
    if not keep:
        raise ValueError(f"no label exceeds the threshold {threshold}")
    labels = [labels[i] for i in keep]
    shares = shares[keep]
    draw = draw[keep]
    nlab = len(labels)
    fig, ax = _fig(figsize=(max(7, 0.28 * len(epochs) + 2), max(3, 0.5 * nlab + 1.5)))
    xs, ys, ss, cs = [], [], [], []
    for i in range(nlab):
        for t, ep in enumerate(epochs):
            if draw[i, t]:
                v = shares[i, t]
                xs.append(ep); ys.append(i); ss.append(v); cs.append(v)
    sc = ax.scatter(xs, ys, s=[3000 * v for v in ss], c=cs, cmap="viridis",
                    vmin=threshold, vmax=max(cs), alpha=0.85, edgecolors="0.3",
                    linewidths=0.4)
    ax.set_yticks(range(nlab))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("epoch"); ax.set_ylim(-0.6, nlab - 0.4)
    ax.invert_yaxis()  # highest-share label on top
    ax.grid(True, axis="y", ls=":", alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("per-residue attention share")
    ax.set_title(f"Label timeline{': ' + title if title else ''}  (dot size = share)")
    fig.tight_layout()
    return fig
