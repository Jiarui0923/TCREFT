"""Model-level "story" for a TCR-pMHC run: the level1_model / pcluster artifacts."""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .cluster import pcluster_residues
from .struct_labels import _REGION_COL, StructLabelLabeler

_MID_CONNECTORS = ["then turns to", "next uses", "after that relies on", "later adds",
                   "then also uses"]


def _epoch_from_key(key):
    """The training epoch a checkpoint key names: 'init_0000' -> 0, 'epoch_0044' -> 44."""
    m = re.findall(r"\d+", str(key))
    return int(m[-1]) if m else 0


def _fragment(seq, pos, window=3):
    """A short sequence window around a residue, lower-casing the flanks, upper-casing the hit."""
    if not seq:
        return "?"
    lo, hi = max(0, pos - window), min(len(seq), pos + window + 1)
    out = []
    for i in range(lo, hi):
        out.append(seq[i].upper() if i == pos else seq[i].lower())
    return "".join(out)


def _epoch_phrase(dominant, covered_range):
    ep = dominant if dominant else (covered_range or [])
    if not ep:
        return "some epochs"
    lo, hi = ep[0], ep[-1]
    return f"epoch {lo}" if lo == hi else f"epochs {lo}-{hi}"


def learn_timeline_md(records, labels_info, model_name):
    """The 'How the model learns' narrative."""
    def label_of(rec):
        info = labels_info.get(rec["cluster_id"], labels_info.get(str(rec["cluster_id"]), {}))
        return info.get("label", f"C{rec['cluster_id']}")

    def sort_key(rec):
        d = rec.get("dominant_epochs") or rec.get("covered_range") or [10 ** 9]
        return min(d)

    ordered = sorted(records, key=sort_key)
    lines = []
    for i, rec in enumerate(ordered):
        if i == 0:
            conn = "starts by keying on"
        elif i == len(ordered) - 1:
            conn = "finally settles on"
        else:
            conn = _MID_CONNECTORS[(i - 1) % len(_MID_CONNECTORS)]
        phrase = _epoch_phrase(rec.get("dominant_epochs"), rec.get("covered_range"))
        lines.append(f"{i + 1}. **{phrase}** - the model {conn} **{label_of(rec)}** "
                     f"({rec['n_residues']} residues).")
    chain = ", then ".join(label_of(r) for r in ordered)
    return (f"# How {model_name} learns TCR-pMHC binding\n\n"
            f"Read from the residue-cluster timeline: over training, {model_name} builds its "
            f"binding explanation in {len(ordered)} stages, each dominated by a distinct group "
            f"of residues (labelled by the TCR-XAI structural interface).\n\n"
            + "\n".join(lines)
            + f"\n\nIn short - the model first keys on **{label_of(ordered[0])}** and "
            f"progressively refines to **{label_of(ordered[-1])}**: {chain}.\n")


def label_epoch_shares(res, tracked, bm, drop_labels=("peptide: contact MHC",),
                       per_residue=False, region=None, exclusive=True, chain_agnostic=False):
    """Per-epoch, per-residue-normalized attention share of each structural label."""
    import numpy as np
    from collections import defaultdict

    from ..eval.label_brhr import REGION_LABELS, bool_label
    from .struct_labels import StructLabelLabeler

    labeler = StructLabelLabeler(bm, tracked)

    def _closest_contact(sid, reg, pos):
        """The residue's single label = its nearest contact partner (None if it contacts none)."""
        hits = []
        for lab in REGION_LABELS.get(reg, ()):
            if not lab.startswith("contact "):
                continue
            try:
                v = bool_label(bm, sid, reg, lab)
            except KeyError:
                continue
            if pos < len(v) and bool(v[pos]):
                hits.append(lab)
        if not hits:
            return None
        if len(hits) == 1:
            return hits[0]
        dists = labeler._residue_dists(sid, reg, pos)  # noqa: SLF001  {contact label: A}
        return min(hits, key=lambda c: dists.get(c, float("inf")))
    id2sample = dict(zip(tracked["track_id"].astype(int).to_numpy(),
                         tracked["sample_id"].astype(str).to_numpy()))
    meta, traj = res["meta"], res["traj"]
    T = traj.shape[1]
    raw_epochs = [_epoch_from_key(k) for k in res["keys"]]
    drop = set(drop_labels or ())

    acc = defaultdict(lambda: np.zeros(T))   # summed importance per label over epochs
    cnt = defaultdict(int)                    # residue count per label (fixed)
    for j, m in enumerate(meta):
        sid = id2sample.get(int(m["sample"]))
        reg = m.get("region")
        if sid is None or reg is None or (region is not None and reg != region):
            continue
        pos = int(m["position"])
        if exclusive:
            lab = _closest_contact(sid, reg, pos)
            labs_here = [lab] if lab else []
        else:
            applicable = set(REGION_LABELS.get(reg, labeler._names))  # noqa: SLF001
            labs_here = labeler._kept_labels(sid, reg, pos, applicable)  # noqa: SLF001
        for lab in labs_here:
            full = f"{reg}: {lab}"  # region-tagged identity, used for exclusion
            if lab in drop or full in drop:
                continue
            # chain-agnostic (global) pools all chains under the bare label name
            key = lab if (region is not None or chain_agnostic) else full
            acc[key] += traj[j]; cnt[key] += 1
    labels = list(acc)
    if not labels:
        return [], sorted(set(raw_epochs)), np.empty((0, len(set(raw_epochs))))
    # per-residue mean importance per label, then normalise across labels each epoch
    mat = np.vstack([acc[l] / (cnt[l] if per_residue else 1) for l in labels])
    col = np.clip(mat.sum(axis=0), 1e-12, None)
    shares = mat / col

    uniq = sorted(set(raw_epochs))
    if len(uniq) != T:
        collapsed = np.zeros((shares.shape[0], len(uniq)))
        for k, e in enumerate(uniq):
            cols = [t for t in range(T) if raw_epochs[t] == e]
            collapsed[:, k] = shares[:, cols].mean(axis=1)
        shares, epochs = collapsed, uniq
    else:
        epochs = raw_epochs

    order = np.argsort(shares.max(axis=1))[::-1]
    labels = [labels[i] for i in order]
    shares = shares[order]
    return labels, epochs, shares


def learn_timeline_md_shares(labels, epochs, shares, model_name, threshold=0.0, delta=1.0,
                             top_k=1):
    """Narrative from per-epoch label shares: the label(s) that dominate each epoch."""
    import numpy as np

    lines = [f"# How {model_name} learns TCR-pMHC binding", "",
             "Read from the label timeline: at each checkpoint, the structural interface "
             "label(s) that dominate the model's attention (share of attention on residues "
             "carrying each label; the near-universal MHC-groove labels are excluded).",
             ""]
    chain = []
    for t, ep in enumerate(epochs):
        col = shares[:, t]
        top = float(col.max()) if col.size else 0.0
        if top < threshold:
            lines.append(f"- epoch {ep}: (no label above {threshold:.0%})")
            continue
        idx = [i for i in range(len(labels))
               if col[i] >= threshold and col[i] >= top * (1 - delta)]
        idx = sorted(idx, key=lambda i: col[i], reverse=True)[:top_k]
        parts = ", ".join(f"**{labels[i]}** ({col[i]:.0%})" for i in idx)
        lines.append(f"- epoch {ep}: {parts}")
        chain.append(labels[idx[0]])
    # de-duplicate consecutive dominants for the summary
    summary = []
    for c in chain:
        if not summary or summary[-1] != c:
            summary.append(c)
    lines += ["", "In short - the dominant label progresses: " + " -> ".join(summary) + "."]
    return "\n".join(lines) + "\n"


def _examples_figure(examples):
    """A small card per representative fragment: the sequence window with the hit highlighted."""
    import matplotlib.pyplot as plt

    n = len(examples)
    fig, axes = plt.subplots(n, 1, figsize=(5, max(1.0, 0.7 * n)), squeeze=False)
    for ax, ex in zip(axes[:, 0], examples):
        ax.axis("off")
        frag = ex["fragment"]
        for j, ch in enumerate(frag):
            hit = ch.isupper()
            ax.text(j * 0.09, 0.55, ch, family="monospace", fontsize=14,
                    color="#b2182b" if hit else "0.35",
                    fontweight="bold" if hit else "normal")
        ax.text(0.0, 0.05, f"{ex['region']} pos {ex['position']}  sig={ex['significance']:.3f}",
                fontsize=7, color="0.4")
        ax.set_xlim(-0.02, 1.0); ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig


def write_cluster_thumbs(res, tracked, thumbs_dir):
    """Write one AA-sequence-heatmap thumbnail per pcluster (the tree/paper image seam)."""
    import numpy as np

    from ..plot.aa_heatmap import save_thumbnail

    os.makedirs(thumbs_dir, exist_ok=True)
    meta, traj, k = res["meta"], res["traj"], res["k"]
    sig = traj.max(axis=1)
    id2row = {int(i): r for r, i in enumerate(tracked["track_id"].to_numpy())}

    def seq_of(sample, region):
        col = _REGION_COL.get(region)
        row = id2row.get(int(sample))
        if col is None or row is None or col not in tracked.columns:
            return ""
        return str(tracked[col].iloc[row])

    for c in range(k):
        members = [j for j in range(len(meta)) if meta[j]["cluster"] == c]
        if not members:
            continue
        j = max(members, key=lambda x: sig[x])
        m = meta[j]
        seq = seq_of(m["sample"], m["region"])
        pos = int(m["position"])
        w = 4
        lo, hi = max(0, pos - w), min(len(seq), pos + w + 1)
        frag = seq[lo:hi]
        imp = np.full(len(frag), 0.35)
        if 0 <= pos - lo < len(imp):
            imp[pos - lo] = 1.0
        save_thumbnail(os.path.join(thumbs_dir, f"cluster_{c}.png"), frag or "?", imp,
                       title=f"C{c} {m['region']}")
    return thumbs_dir


def build_level1_model(run_dir, cfg, bm, out_dir=None, label_mode="auto", top_examples=5,
                       max_clusters=12, long_frac=0.35, top_fraction=0.25, eps=1e-3,
                       tracked=None, res=None, exclude=("contact MHC", "buries MHC"),
                       exclude_keep_regions=("peptide",)):
    """Build the level1_model / pcluster story for one run against one labeled benchmark `bm`."""
    import matplotlib
    matplotlib.use("Agg")

    from ..data.tracked import load_tracked_set
    from ..plot import figures as F

    flow_dir = os.path.join(run_dir, "flow")
    if not os.path.isdir(flow_dir):
        raise FileNotFoundError(f"no flow/ in {run_dir}")
    if tracked is None:
        tracked = load_tracked_set("tcrxai", cfg)
    if out_dir is None:
        out_dir = os.path.join(run_dir, "story", "level1_model", "pcluster")

    if res is None:
        res = pcluster_residues(flow_dir, top_fraction=top_fraction,
                                max_clusters=max_clusters, top_examples=top_examples,
                                long_frac=long_frac, eps=eps)
    if res["k"] == 0:
        return None
    k, keys, meta, traj, matrix = (res["k"], res["keys"], res["meta"], res["traj"],
                                   res["matrix"])
    epochs = [_epoch_from_key(x) for x in keys]
    T = len(keys)

    labeler = StructLabelLabeler(bm, tracked)
    labels_info = labeler.label_clusters_modelwide(res, label_mode=label_mode,
                                                   exclude=exclude,
                                                   exclude_keep_regions=exclude_keep_regions)

    # per-cluster activity and dominance, following cluster._activity
    act = matrix
    nrm = act / np.clip(act.max(axis=1, keepdims=True), 1e-12, None)
    dom = act.argmax(axis=0)
    d_active = act.max(axis=0) > eps
    sig = traj.max(axis=1)  # per-residue peak importance

    id2row = {int(i): r for r, i in enumerate(tracked["track_id"].to_numpy())}

    def _seq(sample, region):
        col = _REGION_COL.get(region)
        row = id2row.get(int(sample))
        if col is None or row is None or col not in tracked.columns:
            return ""
        return str(tracked[col].iloc[row])

    os.makedirs(out_dir, exist_ok=True)
    records, label_json, cluster_alleles = [], {}, {}
    for ci in range(k):
        members = [j for j in range(len(meta)) if meta[j]["cluster"] == ci]
        dominant = [epochs[t] for t in range(T) if d_active[t] and int(dom[t]) == ci]
        covered = sorted(set(epochs[t] for t in range(T) if nrm[ci, t] >= 0.5)
                         | set(dominant))
        covered_range = [min(covered), max(covered)] if covered else []
        ex_members = sorted(members, key=lambda j: sig[j], reverse=True)[:top_examples]
        examples = []
        for j in ex_members:
            m = meta[j]
            seq = _seq(m["sample"], m["region"])
            examples.append({"id": f"{m['sample']}:{m['region']}:{m['position']}",
                             "sample": int(m["sample"]), "region": m["region"],
                             "position": int(m["position"]),
                             "significance": round(float(sig[j]), 6),
                             "fragment": _fragment(seq, int(m["position"]))})
        residues = [f"{meta[j]['sample']}:{meta[j]['region']}:{meta[j]['position']}"
                    for j in members]
        significance = {f"{meta[j]['sample']}:{meta[j]['region']}:{meta[j]['position']}":
                        round(float(sig[j]), 6) for j in members}

        cdir = os.path.join(out_dir, f"cluster_{ci}")
        os.makedirs(cdir, exist_ok=True)
        if examples:
            fig = _examples_figure(examples)
            fig.savefig(os.path.join(cdir, "examples.png"), dpi=120)
            import matplotlib.pyplot as plt
            plt.close(fig)

        # dominant MHC allele among this cluster's member samples (for the twin axis)
        from collections import Counter
        alleles = Counter()
        for j in members:
            r = id2row.get(int(meta[j]["sample"]))
            if r is not None and "MHC" in tracked.columns:
                a = str(tracked["MHC"].iloc[r]).strip()
                if a and a.lower() != "nan":
                    alleles[a] += 1
        dominant_allele = alleles.most_common(1)[0][0] if alleles else ""
        cluster_alleles[ci] = alleles

        rec = {"cluster_id": ci, "n_residues": len(members), "residues": residues,
               "covered_epochs": covered, "covered_range": covered_range,
               "dominant_epochs": dominant, "dominant_allele": dominant_allele,
               "top_examples": [e["id"] for e in examples]}
        full = dict(rec, examples=examples, significance=significance)
        with open(os.path.join(cdir, f"cluster_{ci}.json"), "w") as fh:
            json.dump(full, fh, indent=2)
        records.append(rec)

        info = labels_info.get(ci, {})
        label_json[str(ci)] = {"label": info.get("label", f"C{ci}"),
                               "representative": examples[0]["fragment"] if examples else "",
                               "mode": info.get("mode", "fragment"),
                               "struct_labels": info.get("struct_labels", [])}

    with open(os.path.join(out_dir, "clusters.json"), "w") as fh:
        json.dump({"n_clusters": k, "clusters": records}, fh, indent=2)
    with open(os.path.join(out_dir, "clusters_label.json"), "w") as fh:
        json.dump(label_json, fh, indent=2)

    parts = os.path.normpath(run_dir).split(os.sep)
    model_name = parts[-5] if len(parts) >= 5 else "the model"
    method_name = parts[-3] if len(parts) >= 3 else ""
    scope = parts[-4] if len(parts) >= 4 else ""
    title = _pcluster_title(model_name, method_name, scope, out_dir)
    # group same-label clusters as parent + nested child bars (each keeps its own timing)
    tree_rows, parent_recs, parent_labels = _group_clusters_tree(records, label_json,
                                                                 cluster_alleles)
    import matplotlib.pyplot as plt
    fig = F.plot_cluster_timeline(tree_rows, title=title)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(out_dir, f"cluster_timeline.{ext}"),
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(out_dir, "learn_timeline.md"), "w") as fh:
        fh.write(learn_timeline_md(parent_recs, parent_labels, model_name))
    return out_dir


_MODEL_DISPLAY = {"mixtcrpred": "MixTCRpred", "nettcr2.2": "NetTCR2.2",
                  "tcr-srim": "TCR-SRIM", "tulip": "TULIP"}


def _model_title(model_name, method_name):
    """The timeline title: the model's display name."""
    disp = _MODEL_DISPLAY.get(model_name, model_name)
    if model_name == "tulip":
        return "TULIP-NoMHC" if "nomhc" in method_name.lower() else "TULIP-MHC"
    return disp


# Interpretation-method display names, keyed by a token in the method directory. TCR-SRIM's
# contact-map method is dropped from the title (it is the model's only, by-design attribution).
_METHOD_DISPLAY = [("attnlrp", "AttnLRP"), ("gradcam", "GradCAM"), ("qcai", "QCAI")]

# Training-structure source display names for the structure-regularized TCR-SRIM runs (runs_srim).
_SRIM_SOURCE = {"alphafold3": "AlphaFold3", "boltz2": "Boltz-2", "openfold3": "OpenFold3",
                "tcrmodel2": "TCRModel2", "tfold_tcr": "tFold-TCR",
                "contactmap": "Experimental Structures"}


def _pcluster_title(model_name, method_name, scope, out_dir):
    """Timeline title: `{Model} ({Interp method}) <{MHC allele}> [{predicted structure}]`."""
    if model_name == "tcr-srim" and "runs_srim" in os.path.normpath(out_dir or "").split(os.sep):
        src = (method_name or "")[len("tcrsrim_"):] if (method_name or "").startswith("tcrsrim_") \
            else (method_name or "")
        return f"TCR-SRIM with {_SRIM_SOURCE.get(src, src)}"
    bits = [_model_title(model_name, method_name)]
    if model_name != "tcr-srim":
        low = (method_name or "").lower()
        meth = next((disp for tok, disp in _METHOD_DISPLAY if tok in low), "")
        if meth:
            bits.append(f"({meth})")
    if scope and scope != "pan":
        bits.append(f"<{scope.replace('_', '*')}>")  # HLA-A_02 -> HLA-A*02
    ver = os.path.basename(out_dir or "")
    if ver.startswith("pcluster_"):
        bits.append(f"[{ver[len('pcluster_'):]}]")
    return " ".join(bits)


def _group_clusters_tree(records, label_json, cluster_alleles=None):
    """Group same-label clusters into parent/child timeline rows."""
    from collections import Counter

    def label_of(cid):
        info = label_json.get(cid, label_json.get(str(cid), {}))
        return info.get("label", f"C{cid}")

    def struct_of(cid):  # full ranked [[region-tagged label, residue count], ...]
        info = label_json.get(cid, label_json.get(str(cid), {}))
        return info.get("struct_labels", [])

    def parts_of(lab):
        return [p.strip() for p in str(lab).split(",") if p.strip()]

    n_of = {rec["cluster_id"]: rec.get("n_residues", 0) for rec in records}
    alleles = cluster_alleles or {}

    def distinguishing_label(child_cid, ref_counts, ref_n):
        """The label whose share in the child most exceeds its share `ref_counts / ref_n`."""
        ref_n = max(ref_n, 1)
        c_n = max(n_of.get(child_cid, 0), 1)
        best, best_diff = None, 0.0  # strict positive so an average child stays label-free
        for lab, c in struct_of(child_cid):  # ranked order -> "first" among equal differences
            d = c / c_n - ref_counts.get(lab, 0) / ref_n
            if d > best_diff:
                best, best_diff = lab, d
        return best

    def distinguishing_allele(child_cid, ref_alleles):
        """The MHC allele whose share in the child most exceeds its group share."""
        ref_tot = max(sum(ref_alleles.values()), 1)
        c = alleles.get(child_cid, {})
        c_tot = max(sum(c.values()), 1)
        ranked = c.most_common() if hasattr(c, "most_common") else sorted(
            c.items(), key=lambda kv: -kv[1])
        best, best_diff = None, 0.0
        for al, cnt in ranked:
            d = cnt / c_tot - ref_alleles.get(al, 0) / ref_tot
            if d > best_diff:
                best, best_diff = al, d
        return best

    groups, order = {}, []
    for rec in records:
        lab = label_of(rec["cluster_id"])
        if lab not in groups:
            groups[lab] = []
            order.append(lab)
        groups[lab].append(rec)

    def _row(rec, depth, color_cid, label_lines):
        return {"cluster_id": rec["cluster_id"], "n_residues": rec.get("n_residues", 0),
                "covered_range": rec.get("covered_range") or [],
                "dominant_epochs": rec.get("dominant_epochs") or [],
                "depth": depth, "color_cid": color_cid, "label_lines": label_lines}

    rows, parent_recs, parent_labels = [], [], {}
    for lab in order:
        members = sorted(groups[lab],
                         key=lambda r: (-r.get("n_residues", 0), r["cluster_id"]))
        pcid = members[0]["cluster_id"]  # the group's hue, from its largest cluster
        parent_labels[str(pcid)] = {"label": lab}

        if len(members) == 1:  # a lone cluster: a single row with id, count and label
            m = members[0]
            rows.append(_row(m, 0, pcid,
                             [f"C{pcid} (n={m.get('n_residues', '?')})"] + parts_of(lab)))
            parent_recs.append(m)
            continue

        # a merged group: a synthetic parent whose bar integrates every member
        covered = [c for m in members for c in (m.get("covered_range") or [])]
        dominant = sorted({d for m in members for d in (m.get("dominant_epochs") or [])})
        agg_n = sum(m.get("n_residues", 0) for m in members)
        rows.append({"cluster_id": pcid, "n_residues": agg_n,
                     "covered_range": [min(covered), max(covered)] if covered else [],
                     "dominant_epochs": dominant, "depth": 0, "color_cid": pcid,
                     "label_lines": parts_of(lab)})  # labels only, no id / count
        parent_recs.append({**members[0], "n_residues": agg_n,
                            "covered_range": [min(covered), max(covered)] if covered else [],
                            "dominant_epochs": dominant})

        agg_struct = Counter()
        for m in members:
            for l, c in struct_of(m["cluster_id"]):
                agg_struct[l] += c
        agg_alleles = Counter()
        for m in members:
            agg_alleles.update(alleles.get(m["cluster_id"], {}))

        for m in members:  # every member, the largest included, is shown as a child
            mcid = m["cluster_id"]
            clines = [f"C{mcid} (n={m.get('n_residues', '?')})"]
            diff = (distinguishing_label(mcid, agg_struct, agg_n)
                    or distinguishing_allele(mcid, agg_alleles))
            if diff:
                clines.append(diff)
            rows.append(_row(m, 1, pcid, clines))
    return rows, parent_recs, parent_labels
