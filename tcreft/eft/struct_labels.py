"""Label importance clusters by the structural interface labels of their residues."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ..eval.label_brhr import _AREA_LABEL_PARTNER, AREA_THRESHOLD, REGION_LABELS
from .interplm import representative_motif

# A contact label names an interface partner; the release's `labels.csv` records the residue's
# distance to that partner in one of these columns. Angle labels have no partner distance.
_CONTACT_DIST_COL = {
    "contact CDR1a": "d_cdr1a", "contact CDR2a": "d_cdr2a", "contact CDR3a": "d_cdr3a",
    "contact CDR1b": "d_cdr1b", "contact CDR2b": "d_cdr2b", "contact CDR3b": "d_cdr3b",
    "contact peptide": "d_peptide", "contact MHC": "d_mhc",
}

# The tracked-set column holding each region's sequence, so a (region, position) resolves to
# an amino acid for the representative motif.
_REGION_COL = {
    "peptide": "epitope", "CDR3a": "cdr3_TRA", "CDR3b": "cdr3_TRB",
    "CDR1a": "CDR1a", "CDR2a": "CDR2a", "CDR1b": "CDR1b", "CDR2b": "CDR2b",
}


def _display_name(name):
    """Display renaming for the figures (pcluster and case studies): `angle <region>` collapses to
    `geom+` (the partner is always the residue's own region, so it is redundant); `buries -> buried`.
    `contact <partner>` is left unchanged."""
    if str(name).startswith("angle"):
        return "geom+"
    return str(name).replace("buries", "buried")


class StructLabelLabeler:
    """Label clusters with the dominant interface label of their member residues."""

    def __init__(self, bm, tracked):
        self.bm = bm
        self.tracked = tracked.reset_index(drop=True)
        ids = self.tracked["track_id"].astype(int).to_numpy()
        self._id2row = {int(i): r for r, i in enumerate(ids)}
        self._id2sample = dict(zip(ids, self.tracked["sample_id"].astype(str).to_numpy()))
        self._names = list(bm.label_names())
        self._dist_cache = {}
        try:
            self._labels_df = bm.labels if bm.has_labels else None
        except Exception:  # noqa: BLE001
            self._labels_df = None

    def _residue(self, track_id, region, position):
        col = _REGION_COL.get(region)
        row = self._id2row.get(int(track_id))
        if col is None or row is None or col not in self.tracked.columns:
            return None
        seq = str(self.tracked[col].iloc[row])
        return seq[position] if position < len(seq) else None

    def _residue_dists(self, sample_id, region, position):
        """Per-partner distances for one residue, from the release's `labels.csv`."""
        if self._labels_df is None:
            return {}
        key = (sample_id, region)
        sub = self._dist_cache.get(key)
        if sub is None:
            df = self._labels_df
            sub = df[(df["sample_id"].astype(str) == str(sample_id))
                     & (df["chain"] == region)].sort_values("position")
            self._dist_cache[key] = sub
        if position >= len(sub):
            return {}
        row = sub.iloc[position]
        out = {}
        for lab, col in _CONTACT_DIST_COL.items():
            if col in sub.columns:
                v = row[col]
                if pd.notna(v):
                    out[lab] = float(v)
        return out

    def _kept_labels(self, sample_id, region, position, applicable):
        """The label names one residue contributes, collapsing multi-contacts to the closest."""
        try:
            lm = self.bm.label_matrix(sample_id, region)
        except KeyError:
            lm = None
        present = []
        for name in applicable:
            if name in _AREA_LABEL_PARTNER:  # SASA "buries <partner>" label, from the area block
                try:
                    av = self.bm.area_vector(sample_id, region, _AREA_LABEL_PARTNER[name])
                except (KeyError, AttributeError, FileNotFoundError):
                    continue
                if position < len(av) and float(np.nan_to_num(av[position])) > AREA_THRESHOLD:
                    present.append(name)
            elif lm is not None and position < len(lm) and name in self._names:
                if bool(lm[position][self._names.index(name)]):
                    present.append(name)
        contacts = [n for n in present if n in _CONTACT_DIST_COL]
        others = [n for n in present if n not in _CONTACT_DIST_COL]  # angle + SASA labels
        if len(contacts) > 1:
            dists = self._residue_dists(sample_id, region, position)
            if dists:
                closest = min(contacts, key=lambda n: dists.get(n, math.inf))
                contacts = [closest]
        return contacts + others

    def label_clusters(self, cluster_result, region):
        """Return `{cluster_id: {"label","representative","struct_labels","n_residues"}}`."""
        applicable = set(REGION_LABELS.get(region, self._names))
        by_cluster = defaultdict(list)
        for m in cluster_result.get("meta", []):
            by_cluster[int(m["cluster"])].append(m)

        out = {}
        for cid, members in by_cluster.items():
            counts = Counter()
            residues = []
            for m in members:
                tid, pos = int(m["sample"]), int(m["position"])
                aa = self._residue(tid, region, pos)
                if aa is not None:
                    residues.append(aa)
                sid = self._id2sample.get(tid)
                if sid is None:
                    continue
                for name in self._kept_labels(sid, region, pos, applicable):
                    counts[name] += 1
            ranked = counts.most_common()
            label = ranked[0][0] if ranked else "(no label)"
            out[cid] = {"label": label,
                        "representative": representative_motif(residues),
                        "struct_labels": ranked,
                        "n_residues": len(members)}
        return out

    def label_clusters_modelwide(self, cluster_result, label_mode="auto", dominance=0.5,
                                 top_k=2, exclude=("contact MHC", "buries MHC"),
                                 exclude_keep_regions=("peptide",)):
        """Label model-wide clusters (residues pooled across chains) by structural labels."""
        by_cluster = defaultdict(list)
        for m in cluster_result.get("meta", []):
            by_cluster[int(m["cluster"])].append(m)
        # drop `exclude` labels on every region except `exclude_keep_regions` (e.g. MHC labels off
        # the TCR chains but kept on the peptide).
        excluded = set(exclude or ())
        keep_regions = set(exclude_keep_regions or ())

        def _fmt(pair):
            return f"{pair[0]}: {_display_name(pair[1])}"

        out = {}
        for cid, members in by_cluster.items():
            counts = Counter()  # (region, label) -> residue count
            residues = []
            for m in members:
                tid, pos, region = int(m["sample"]), int(m["position"]), m.get("region")
                aa = self._residue(tid, region, pos)
                if aa is not None:
                    residues.append(aa)
                sid = self._id2sample.get(tid)
                if sid is None or region is None:
                    continue
                applicable = set(REGION_LABELS.get(region, self._names))
                for name in self._kept_labels(sid, region, pos, applicable):
                    if name in excluded and region not in keep_regions:  # drop MHC on TCR chains
                        continue
                    counts[(region, name)] += 1
            ranked = counts.most_common()
            rep = representative_motif(residues)
            n = len(members)

            if not ranked:
                label, mode = rep, "fragment"
            elif label_mode == "fragment":
                label, mode = rep, "fragment"
            elif label_mode == "dominant":
                label, mode = _fmt(ranked[0][0]), "dominant"
            elif label_mode == "top":
                label, mode = ", ".join(_fmt(p) for p, _ in ranked[:top_k]), "top"
            else:  # auto cascade: dominant -> top -> fragment
                share = ranked[0][1] / max(n, 1)
                if share >= dominance:
                    label, mode = _fmt(ranked[0][0]), "dominant"
                else:
                    label, mode = ", ".join(_fmt(p) for p, _ in ranked[:top_k]), "top"
            out[cid] = {"label": label, "mode": mode, "representative": rep,
                        "struct_labels": [[_fmt(p), c] for p, c in ranked],
                        "n_residues": n}
        return out

    def node_label(self, metas):
        """A separation-tree node's label: the most specific shared descriptor."""
        tids = {int(m["sample"]) for m in metas}
        alleles = set()
        for tid in tids:
            row = self._id2row.get(tid)
            if row is not None and "MHC" in self.tracked.columns:
                a = str(self.tracked["MHC"].iloc[row]).strip()
                if a and a.lower() != "nan":
                    alleles.add(a)
        counts = Counter()
        residues = []
        for m in metas:
            tid, pos, region = int(m["sample"]), int(m["position"]), m.get("region")
            aa = self._residue(tid, region, pos)
            if aa is not None:
                residues.append(aa)
            sid = self._id2sample.get(tid)
            if sid is None or region is None:
                continue
            applicable = set(REGION_LABELS.get(region, self._names))
            for name in self._kept_labels(sid, region, pos, applicable):
                counts[name] += 1  # label name only (region-agnostic), as the user's examples
        rep = representative_motif(residues)
        seg = []
        if len(alleles) == 1:
            seg.append(next(iter(alleles)))
        if counts:
            seg.append(counts.most_common(1)[0][0])
        if rep and rep != "?":
            seg.append(rep)  # representative_motif already returns a bracketed motif
        label = " · ".join(seg) if seg else "mixed"
        return {"label": label, "allele": sorted(alleles),
                "struct_labels": counts.most_common(4), "fragment": rep}

    def residue_primary_label(self, sample_id, region, position):
        """One region-tagged structural label for a residue (its closest contact / angle / SASA)."""
        applicable = set(REGION_LABELS.get(region, self._names))
        kept = self._kept_labels(sample_id, region, position, applicable)
        return f"{region}: {_display_name(kept[0])}" if kept else None
