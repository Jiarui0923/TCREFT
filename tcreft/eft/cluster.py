"""Feature clustering of important residue regions (Step 5)."""
from __future__ import annotations

import numpy as np

from ..utils.sequences import contiguous_regions


def _standardize(features):
    """Z-score each feature column so clustering is not dominated by scale."""
    features = np.asarray(features, dtype=float)
    mu = np.nanmean(features, axis=0)
    sd = np.nanstd(features, axis=0)
    sd[sd == 0] = 1.0
    return np.nan_to_num((features - mu) / sd)


def choose_k(features, k_min=3, k_max=12, random_state=0):
    """Pick the cluster count in [k_min, k_max] maximising the silhouette score."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = _standardize(features)
    n = len(X)
    if n <= k_min:
        return max(1, n)
    hi = min(k_max, n - 1)
    best_k, best_s = k_min, -np.inf
    for k in range(k_min, hi + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(X, labels)
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def cluster_features(features, k_min=3, k_max=12, random_state=0):
    """KMeans-cluster feature rows (standardized) with an auto-selected k."""
    from sklearn.cluster import KMeans

    features = np.asarray(features, dtype=float)
    if len(features) == 0:
        return np.array([], dtype=int), np.empty((0, 0)), 0
    X = _standardize(features)
    k = choose_k(features, k_min, k_max, random_state)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    labels = km.labels_
    centers = np.vstack([features[labels == c].mean(axis=0) for c in range(k)])
    return labels, centers, k


def collect_region_residues(adaptor, model, df, importance, region, device="cpu",
                            threshold=None, top_fraction=0.25, min_len=1):
    """Gather residue features from the important spans of one region across samples."""
    feats = adaptor.features(model, df, region, device=device)
    rows, meta = [], []
    for i in range(len(df)):
        if i not in feats:
            continue
        fmat = np.asarray(feats[i])  # [len(seq), feat_dim]
        spans = contiguous_regions(importance[i][:len(fmat)], threshold=threshold,
                                   top_fraction=top_fraction, min_len=min_len)
        for (s, e) in spans:
            for pos in range(s, min(e, len(fmat))):
                rows.append(fmat[pos])
                meta.append({"sample": i, "region": region, "span": (s, e),
                             "position": pos})
    if not rows:
        return {"features": np.empty((0, 0)), "meta": []}
    return {"features": np.vstack(rows), "meta": meta}


def cluster_importance_trajectory(flow_dir, region, top_fraction=0.25, k_min=3, k_max=12,
                                  random_state=0):
    """Cluster residues by their attribution trajectory (pure run-folder, for Step 8)."""
    from .flow import REGION_SLICES, read_flow

    keys, stacks, ids, _attrs = read_flow(flow_dir)
    att = stacks["attribution"]  # [N, 119, T]
    s, t = REGION_SLICES[region]
    block = att[:, s:t, :]  # [N, w, T]
    T = block.shape[2]
    final = block[:, :, -1]
    thr = np.nanquantile(final[np.isfinite(final)], 1 - top_fraction) if np.isfinite(
        final).any() else np.inf

    traj, meta = [], []
    for i in range(block.shape[0]):
        for p in range(block.shape[1]):
            v = block[i, p]
            if np.isfinite(v).all() and final[i, p] >= thr:
                traj.append(v)
                meta.append({"sample": int(ids[i]), "position": p})
    if not traj:
        return {"matrix": np.empty((0, T)), "keys": keys, "meta": [], "k": 0}
    traj = np.vstack(traj)
    labels, _centers, k = cluster_features(traj, k_min, k_max, random_state)
    mat = np.vstack([traj[labels == c].mean(axis=0) for c in range(k)])
    for m, lab in zip(meta, labels):
        m["cluster"] = int(lab)
    # `traj` is the per-residue importance-over-checkpoints matrix [n_residues, T] and
    # `labels` the per-residue cluster id, both aligned to `meta`; the scatter figure uses
    # them for a fixed 2-D layout coloured by each checkpoint's importance.
    return {"matrix": mat, "keys": keys, "meta": meta, "k": k,
            "traj": traj, "labels": labels}


def _cluster_centroids(X, labels):
    labs = sorted(set(int(l) for l in labels))
    return {c: X[labels == c].mean(axis=0) for c in labs}


def _relabel_contiguous(labels):
    """Map arbitrary cluster ids to a contiguous 0..k-1 range, preserving grouping."""
    remap = {c: i for i, c in enumerate(sorted(set(int(l) for l in labels)))}
    return np.array([remap[int(l)] for l in labels], dtype=int)


def _merge_small(labels, X, min_size):
    """Fold clusters smaller than `min_size` into their nearest centroid (Euclidean)."""
    labels = labels.copy()
    while True:
        labs = sorted(set(int(l) for l in labels))
        if len(labs) <= 1:
            break
        sizes = {c: int((labels == c).sum()) for c in labs}
        small = min(sizes, key=lambda c: sizes[c])
        if sizes[small] >= min_size:
            break
        cents = _cluster_centroids(X, labels)
        others = [c for c in labs if c != small]
        tgt = min(others, key=lambda c: float(np.linalg.norm(cents[c] - cents[small])))
        labels[labels == small] = tgt
        labels = _relabel_contiguous(labels)
    return labels


def _activity(labels, role_mag, eps):
    """Per-cluster mean role magnitude over checkpoints, and the per-epoch dominant cluster."""
    labs = sorted(set(int(l) for l in labels))
    act = np.stack([role_mag[labels == c].mean(axis=0) for c in labs])  # [n_cl, T]
    nrm = act / np.clip(act.max(axis=1, keepdims=True), 1e-12, None)
    dom = act.argmax(axis=0)                 # which cluster (row) dominates each epoch
    d_active = act.max(axis=0) > eps         # epoch has real activity
    return labs, act, nrm, dom, d_active


def _merge_nondominating(labels, role_mag, eps):
    """Fold any cluster that dominates no active epoch into the cluster owning its peak epoch."""
    labels = labels.copy()
    while True:
        labs, act, _nrm, dom, d_active = _activity(labels, role_mag, eps)
        if len(labs) <= 1:
            break
        dominates = {labs[int(dom[t])] for t in range(len(d_active)) if d_active[t]}
        nondom = [c for c in labs if c not in dominates]
        if not nondom:
            break
        c = nondom[0]
        row = labs.index(c)
        peak_t = int(act[row].argmax())
        owner = labs[int(dom[peak_t])]  # cluster dominating this cluster's peak epoch
        if owner == c:  # degenerate: it does peak-own; drop it into the next best row
            others = [x for x in labs if x != c]
            if not others:
                break
            owner = others[0]
        labels[labels == c] = owner
        labels = _relabel_contiguous(labels)
    return labels


def _dominance_span(labels, role_mag, eps):
    """The [first,last] checkpoint index each cluster dominates (or None)."""
    labs, _act, _nrm, dom, d_active = _activity(labels, role_mag, eps)
    spans = {}
    for row, c in enumerate(labs):
        ts = [t for t in range(len(d_active)) if d_active[t] and int(dom[t]) == row]
        spans[c] = (min(ts), max(ts)) if ts else None
    return spans


def pcluster_residues(flow_dir, top_fraction=0.25, max_clusters=12, top_examples=5,
                      long_frac=0.35, eps=1e-3, seed=0):
    """Model-wide prototype-style clustering of residues."""
    from sklearn.cluster import KMeans

    from .flow import CANONICAL_REGIONS, REGION_SLICES, read_flow

    keys, stacks, ids, _attrs = read_flow(flow_dir)
    att = stacks["attribution"]  # [N, 119, T]
    T = att.shape[2]

    traj, meta = [], []
    for name, _w in CANONICAL_REGIONS:
        if name == "MHC":  # a single allele token, not residues
            continue
        s, e = REGION_SLICES[name]
        for i in range(att.shape[0]):
            block = att[i, s:e, :]  # [w, T]
            for p in range(block.shape[0]):
                v = block[p]
                if np.isfinite(v).all() and v.max() > 0:
                    traj.append(v.astype(float))
                    meta.append({"sample": int(ids[i]), "region": name, "position": p})
    if not traj:
        return {"matrix": np.empty((0, T)), "keys": keys, "meta": [], "k": 0,
                "traj": np.empty((0, T))}
    traj = np.vstack(traj)  # [M, T] role magnitude per residue

    # Keep the residues that mattered at some checkpoint (peak in the top fraction).
    peak = traj.max(axis=1)
    thr = np.quantile(peak, 1.0 - top_fraction)
    keep = peak >= thr
    traj = traj[keep]
    meta = [m for m, k in zip(meta, keep) if k]
    if len(traj) == 0:
        return {"matrix": np.empty((0, T)), "keys": keys, "meta": [], "k": 0,
                "traj": np.empty((0, T))}

    # Cluster the L1-normalized activity profile (when in training the residue is active).
    Xn = traj / np.clip(traj.sum(axis=1, keepdims=True), 1e-12, None)
    n = len(Xn)
    k0 = min(max_clusters, n)
    labels = (KMeans(n_clusters=k0, n_init=10, random_state=seed).fit_predict(Xn)
              if k0 >= 2 else np.zeros(n, dtype=int))
    labels = _merge_small(labels, Xn, top_examples)
    labels = _merge_nondominating(labels, traj, eps)

    # Split cascade: break the longest-dominating cluster into finer stages, up to the cap.
    while len(set(labels.tolist())) < max_clusters:
        spans = _dominance_span(labels, traj, eps)
        widths = {c: (sp[1] - sp[0]) for c, sp in spans.items() if sp is not None}
        if not widths:
            break
        cand = max(widths, key=lambda c: widths[c])
        members = np.where(labels == cand)[0]
        room = max_clusters - len(set(labels.tolist()))
        if widths[cand] <= long_frac * T or len(members) < 2 * top_examples or room < 1:
            break
        k_sub = max(2, min(int(round(widths[cand] / max(long_frac * T / 2, 1))),
                           len(members) // top_examples, room + 1))
        sub = KMeans(n_clusters=k_sub, n_init=10, random_state=seed).fit_predict(Xn[members])
        new_id = max(set(labels.tolist())) + 1
        for j, m in enumerate(members):
            labels[m] = cand if sub[j] == 0 else new_id + sub[j] - 1
        labels = _relabel_contiguous(labels)
    labels = _merge_small(labels, Xn, top_examples)

    # Order clusters by their first covered epoch (normalized activity >= 0.5), then re-id.
    labs, _act, nrm, _dom, _da = _activity(labels, traj, eps)
    first_cov = []
    for row, c in enumerate(labs):
        cov = np.where(nrm[row] >= 0.5)[0]
        first_cov.append((int(cov[0]) if len(cov) else T, c))
    order = [c for _, c in sorted(first_cov)]
    remap = {c: i for i, c in enumerate(order)}
    labels = np.array([remap[int(l)] for l in labels], dtype=int)

    k = len(set(labels.tolist()))
    mat = np.vstack([traj[labels == c].mean(axis=0) for c in range(k)])
    for m, lab in zip(meta, labels):
        m["cluster"] = int(lab)
    return {"matrix": mat, "keys": keys, "meta": meta, "k": k, "traj": traj}


def cluster_region(adaptor, model, df, importance, region, device="cpu",
                   k_min=3, k_max=12, top_fraction=0.25, random_state=0):
    """Cluster the important residues of one region separately (Step 5)."""
    got = collect_region_residues(adaptor, model, df, importance, region, device=device,
                                  top_fraction=top_fraction)
    feats, meta = got["features"], got["meta"]
    if len(meta) == 0:
        return {"meta": [], "centers": np.empty((0, 0)), "k": 0}
    labels, centers, k = cluster_features(feats, k_min, k_max, random_state)
    for m, lab in zip(meta, labels):
        m["cluster"] = int(lab)
    return {"meta": meta, "centers": centers, "k": k, "features": feats}
