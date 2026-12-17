"""Per-sample case studies."""
from __future__ import annotations

import json
import os

import numpy as np

from .flow import CANONICAL_REGIONS, REGION_SLICES, read_flow
from .struct_labels import _REGION_COL

_REGIONS = [n for n, _w in CANONICAL_REGIONS if n != "MHC"]


def _select_samples(stacks, ids, tracked, n=4):
    """Pick a few representative complexes: highest final binding score, allele-diverse."""
    id2row = {int(i): r for r, i in enumerate(tracked["track_id"].to_numpy())}
    score = stacks["score"][:, -1] if "score" in stacks else np.zeros(len(ids))
    order = np.argsort(score)[::-1]
    picked, seen_alleles = [], set()
    for j in order:
        tid = int(ids[j])
        row = id2row.get(tid)
        if row is None:
            continue
        allele = str(tracked["MHC"].iloc[row]) if "MHC" in tracked.columns else ""
        if allele in seen_alleles and len(picked) < n:
            continue
        picked.append(j); seen_alleles.add(allele)
        if len(picked) >= n:
            break
    return picked


def _overview_fig(att_row, seqs, out_path):
    """Stacked per-region AA-sequence heatmaps at the final checkpoint."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..plot.aa_heatmap import render_aa_heatmap

    regions = [r for r in _REGIONS if seqs.get(r)]
    fig, axes = plt.subplots(len(regions), 1, figsize=(8, 0.8 * len(regions) + 0.5),
                             squeeze=False)
    for ax, r in zip(axes[:, 0], regions):
        s, e = REGION_SLICES[r]
        seq = seqs[r]
        imp = np.asarray(att_row[s:e][:len(seq)], float)
        imp = np.nan_to_num(imp)
        render_aa_heatmap(seq, imp, ax=ax, title=r)
    fig.tight_layout(); fig.savefig(out_path); fig.savefig(out_path[:-4] + ".png", dpi=140)
    plt.close(fig)


def _timeline_fig(att, row, keys, out_path):
    """The complex's per-region attention mass over checkpoints."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = att.shape[2]
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in _REGIONS:
        s, e = REGION_SLICES[r]
        mass = np.nansum(att[row, s:e, :], axis=0)
        if np.isfinite(mass).any() and mass.max() > 0:
            ax.plot(range(T), mass, marker=".", ms=3, label=r)
    ax.set_xlabel("checkpoint"); ax.set_ylabel("attention mass")
    ax.set_title("Per-region attention over training"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_path); fig.savefig(out_path[:-4] + ".png", dpi=140)
    plt.close(fig)


def build_case_studies(run_dir, cfg, bm, tracked, res, out_root=None, n=4):
    """Auto-select a few complexes and write their case-study folders from the flow."""
    import matplotlib
    matplotlib.use("Agg")

    flow_dir = os.path.join(run_dir, "flow")
    keys, stacks, ids, _ = read_flow(flow_dir)
    att = stacks["attribution"]
    if out_root is None:
        out_root = os.path.join(run_dir, "case_studies")
    os.makedirs(out_root, exist_ok=True)

    id2row = {int(i): r for r, i in enumerate(tracked["track_id"].to_numpy())}
    # residues per (track_id) -> cluster assignments, from the pcluster meta
    by_sample = {}
    traj = res["traj"]
    sig = traj.max(axis=1) if len(traj) else np.array([])
    for j, m in enumerate(res["meta"]):
        by_sample.setdefault(int(m["sample"]), []).append((j, m))

    written = []
    for jrow in _select_samples(stacks, ids, tracked, n=n):
        tid = int(ids[jrow]); trow = id2row.get(tid)
        if trow is None:
            continue
        epitope = str(tracked["epitope"].iloc[trow]) if "epitope" in tracked.columns else ""
        allele = str(tracked["MHC"].iloc[trow]) if "MHC" in tracked.columns else ""
        sid = str(tracked["sample_id"].iloc[trow]) if "sample_id" in tracked.columns else str(tid)
        tag = f"{sid}_{epitope}".replace("/", "_")
        cdir = os.path.join(out_root, tag)
        os.makedirs(cdir, exist_ok=True)
        seqs = {r: (str(tracked[_REGION_COL[r]].iloc[trow]) if _REGION_COL.get(r)
                    in tracked.columns else "") for r in _REGIONS if r in _REGION_COL}

        _overview_fig(att[jrow, :, -1], seqs, os.path.join(cdir, "overview.pdf"))
        _timeline_fig(att, jrow, keys, os.path.join(cdir, "timeline.pdf"))

        # clusters this complex contributes to, with early-vs-late verdict
        clusters = {}
        for j, m in by_sample.get(tid, []):
            c = int(m["cluster"])
            first, last = float(traj[j][0]), float(traj[j][-1])
            clusters.setdefault(c, []).append((first, last, float(sig[j])))
        cluster_recs = []
        cl_dir = os.path.join(cdir, "clusters")
        for c, vals in sorted(clusters.items(), key=lambda kv: -max(v[2] for v in kv[1]))[:5]:
            early = float(np.mean([v[0] for v in vals]))
            late = float(np.mean([v[1] for v in vals]))
            cluster_recs.append({"cluster": c, "n_residues": len(vals),
                                 "attention_early": round(early, 4),
                                 "attention_late": round(late, 4),
                                 "verdict": "stable" if early > 0.3 * late else "emerging"})
        # per-cluster AA heatmap for this complex (its residues in the cluster)
        os.makedirs(cl_dir, exist_ok=True)
        from ..plot.aa_heatmap import save_thumbnail
        for c, vals in clusters.items():
            members = [(j, m) for (j, m) in by_sample.get(tid, []) if int(m["cluster"]) == c]
            if not members:
                continue
            j, m = max(members, key=lambda x: sig[x[0]])
            region = m["region"]; pos = int(m["position"])
            seq = seqs.get(region, "")
            s, e = REGION_SLICES[region]
            imp = np.nan_to_num(np.asarray(att[jrow, s:e, -1][:len(seq)], float))
            ccl = os.path.join(cl_dir, f"cluster_{c}"); os.makedirs(ccl, exist_ok=True)
            save_thumbnail(os.path.join(ccl, "fragment.png"), seq or "?", imp,
                           title=f"C{c} {region}")

        summary = {"tag": tag, "sample_id": sid, "epitope": epitope, "mhc_allele": allele,
                   "binder": int(stacks["label"][jrow]) if "label" in stacks else None,
                   "final_score": float(stacks["score"][jrow, -1]) if "score" in stacks
                   else None, "clusters": cluster_recs}
        with open(os.path.join(cdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        written.append(cdir)
    return written


def _local_pdb(pdb_id, pdb_dir):
    """A local PDB/mmCIF path for `pdb_id`, or None (never downloads)."""
    for ext in ("pdb", "cif"):
        p = os.path.join(pdb_dir, f"{str(pdb_id).lower()}.{ext}")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def build_flip_case_study(run_dir, cfg, bm, tracked, pair=("TCRX0226", "TCRX0227"),
                          n_changepoints=6, device="cpu", out_root=None,
                          mode="pymol", cache_dir=None, pdb_dir=None, pymol_python=None):
    """Sample-level case study for a flipped-orientation pair."""
    import json
    import subprocess

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..eval.benchmark_perf import sample_scores_over_keys
    from ..plot import figures as F
    from .model_story import _model_title

    flow = os.path.join(run_dir, "flow")
    out_root = out_root or os.path.join(run_dir, "case_studies")
    cache_dir = cache_dir or os.path.join(out_root, "pdb_cache")
    pdb_dir = pdb_dir or cache_dir
    pymol_python = pymol_python or os.environ.get("PMOL_PYTHON", "python")
    parts = os.path.normpath(run_dir).split(os.sep)
    model = parts[-5] if len(parts) >= 5 else ""
    method = parts[-3] if len(parts) >= 3 else ""
    modes = ["sequence", "structure"] if mode == "both" else [mode]
    written = []
    for sid in pair:
        keys = F.change_epoch_keys(flow, tracked, sid, n_changepoints=n_changepoints)
        scores = sample_scores_over_keys(run_dir, cfg, [sid], keys, device=device)
        hit = tracked[tracked["sample_id"].astype(str) == str(sid)]
        pep = str(hit["epitope"].iloc[0]) if len(hit) else ""
        title = f"{_model_title(model, method)}   {sid}   {pep}"
        cdir = os.path.join(out_root, f"flip_{sid}")
        os.makedirs(cdir, exist_ok=True)
        for m in modes:
            if m == "pymol":
                from ..plot.pymol_case_study import prepare_case_study
                data = prepare_case_study(flow, tracked, bm, sid, scores_by_key=scores,
                                          n_changepoints=n_changepoints, title=title,
                                          model_name=_model_title(model, method))
                pdb = _local_pdb(data["pdb_id"], pdb_dir)
                if pdb is None:
                    raise FileNotFoundError(
                        f"no local PDB for {data['pdb_id']} in {pdb_dir} (pymol mode does not "
                        "download; place the structure there)")
                dj = os.path.join(cdir, "case_study_pymol.json")
                out = os.path.join(cdir, "case_study_pymol.png")
                with open(dj, "w") as fh:
                    json.dump(data, fh)
                subprocess.run([pymol_python, "-m", "tcreft.plot.pymol_case_study",
                                dj, pdb, out], check=True)
                written.append(cdir)
                continue
            if m == "structure":
                fig = F.plot_sample_case_study_structure(
                    flow, tracked, bm, sid, scores_by_key=scores,
                    n_changepoints=n_changepoints, cache_dir=cache_dir, title=title)
                stem = "case_study_structure"
            else:
                fig = F.plot_sample_case_study(flow, tracked, bm, sid, scores_by_key=scores,
                                               n_changepoints=n_changepoints, title=title)
                stem = "case_study"
            for ext in ("png", "svg", "pdf"):
                fig.savefig(os.path.join(cdir, f"{stem}.{ext}"),
                            dpi=150 if ext == "png" else None, bbox_inches="tight")
            plt.close(fig)
        written.append(cdir)
    return written
