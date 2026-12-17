"""Group class-separation tree."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import numpy as np


def _epoch_from_key(key):
    import re
    m = re.findall(r"\d+", str(key))
    return int(m[-1]) if m else 0


def _sep(u, v):
    """Attribution separation in [0,1]: half the cosine distance between two cluster vectors."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    cos = float(np.dot(u, v) / (nu * nv))
    return max(0.0, min(1.0, 0.5 * (1.0 - cos)))


def group_cluster_tensor(res, tracked):
    """G[g,c,t] = mean attribution of group g's residues in cluster c at checkpoint t."""
    id2group = dict(zip(tracked["track_id"].astype(int).to_numpy(),
                        tracked["group_id"].astype(int).to_numpy()))
    glabel = dict(zip(tracked["group_id"].astype(int).to_numpy(),
                      tracked["group_label"].astype(str).to_numpy()))
    meta, traj, k = res["meta"], res["traj"], res["k"]
    T = traj.shape[1]
    acc = defaultdict(list)
    gmeta = defaultdict(list)
    present = set()
    for j, m in enumerate(meta):
        g = id2group.get(int(m["sample"]))
        if g is None:
            continue
        present.add(g)
        acc[(g, int(m["cluster"]))].append(traj[j])
        gmeta[g].append(m)
    groups = sorted(present)
    gidx = {g: i for i, g in enumerate(groups)}
    G = np.zeros((len(groups), k, T))
    for (g, c), rows in acc.items():
        G[gidx[g], c] = np.mean(rows, axis=0)
    group_labels = [glabel.get(g, str(g)) for g in groups]
    ordered_gmeta = [gmeta[g] for g in groups]
    return G, groups, group_labels, ordered_gmeta


def _split_epoch(G, S1, S2, epochs, theta, persistence=0.6):
    """First checkpoint where the two sides' mean cluster-attention separate past `theta`."""
    T = G.shape[2]
    sep_t = np.array([_sep(G[S1, :, t].mean(0), G[S2, :, t].mean(0)) for t in range(T)])
    for t in range(T):
        if sep_t[t] >= theta and sep_t[t:].mean() >= theta * persistence:
            return epochs[t], sep_t
    return epochs[-1], sep_t


def _attribute(G, S1, S2, t_idx, top=3):
    """Clusters whose attention most separates the two sides at checkpoint t_idx."""
    phi = G[S1, :, t_idx].mean(0) - G[S2, :, t_idx].mean(0)  # [k]
    order = np.argsort(np.abs(phi))[::-1]
    denom = float(np.abs(phi).sum()) or 1.0
    out = []
    for c in order[:top]:
        if abs(phi[c]) <= 0:
            continue
        out.append({"cluster": int(c), "share": float(abs(phi[c]) / denom),
                    "sign": int(np.sign(phi[c]))})
    return out


def _faithfulness(G, S1, S2, clusters, material=0.02, seed=0):
    """Feature-space ablation: does zeroing the attributed clusters collapse the separation?"""
    k = G.shape[1]
    c1, c2 = G[S1, :, -1].mean(0), G[S2, :, -1].mean(0)
    base = _sep(c1, c2)
    abl = [c["cluster"] for c in clusters]
    m1, m2 = c1.copy(), c2.copy()
    m1[abl] = 0.0; m2[abl] = 0.0
    after = _sep(m1, m2)
    drop = base - after
    rng = np.random.default_rng(seed)
    ctrl_drops = []
    others = [c for c in range(k) if c not in abl]
    for _ in range(5):
        pick = rng.choice(others, size=min(len(abl), len(others)), replace=False) if others else []
        r1, r2 = c1.copy(), c2.copy()
        r1[list(pick)] = 0.0; r2[list(pick)] = 0.0
        ctrl_drops.append(base - _sep(r1, r2))
    ctrl = float(np.mean(ctrl_drops)) if ctrl_drops else 0.0
    return {"passed": bool(drop >= material and drop > ctrl), "sep_baseline": round(base, 4),
            "sep_after_ablation": round(after, 4), "drop": round(drop, 4),
            "ctrl_drop": round(ctrl, 4), "n_ablated": len(abl),
            "attributed_clusters": abl}


def build_sep_tree(run_dir, cfg, bm, tracked, res, out_dir, theta=0.2, top=3,
                   block=12, labeler=None):
    """Build and persist the group separation tree; return the structure for rendering."""
    from scipy.cluster.hierarchy import leaves_list, linkage, to_tree
    from scipy.spatial.distance import squareform

    from .struct_labels import StructLabelLabeler

    if labeler is None:
        labeler = StructLabelLabeler(bm, tracked)
    G, groups, group_labels, gmeta = group_cluster_tensor(res, tracked)
    n = len(groups)
    epochs = [_epoch_from_key(x) for x in res["keys"]]
    os.makedirs(out_dir, exist_ok=True)
    if n < 3:
        with open(os.path.join(out_dir, "tree.json"), "w") as fh:
            json.dump({"n_leaves": n, "beats": [], "nodes": []}, fh, indent=2)
        return None

    D = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            d = _sep(G[a, :, -1], G[b, :, -1])
            D[a, b] = D[b, a] = d
    Z = linkage(squareform(D, checks=False), method="average")
    root = to_tree(Z)
    leaf_order = list(leaves_list(Z))

    # Walk the tree, numbering internal nodes and computing per-split records.
    nodes, beats = {}, []
    counter = [0]

    def leaves_of(nd):
        if nd.is_leaf():
            return [nd.id]
        return leaves_of(nd.left) + leaves_of(nd.right)

    def visit(nd):
        if nd.is_leaf():
            return
        visit(nd.left); visit(nd.right)
        S1, S2 = leaves_of(nd.left), leaves_of(nd.right)
        nid = f"n{counter[0]}"; counter[0] += 1
        ep, sep_t = _split_epoch(G, S1, S2, epochs, theta)
        t_idx = int(np.argmin([abs(e - ep) for e in epochs]))
        resp = _attribute(G, S1, S2, t_idx, top=top)
        faith = _faithfulness(G, S1, S2, resp)
        metas = [m for gi in (S1 + S2) for m in gmeta[gi]]
        lab = labeler.node_label(metas)
        for c in resp:
            c["thumbnail"] = os.path.join("..", "logs", "cluster_thumbs",
                                          f"cluster_{c['cluster']}.png")
        nodes[nid] = {"node_id": nid, "split_epoch": int(ep),
                      "subgroup_left": [group_labels[i] for i in S1[:5]],
                      "subgroup_right": [group_labels[i] for i in S2[:5]],
                      "n_members": len(S1) + len(S2), "responsible_clusters": resp,
                      "faithfulness": faith, "label": lab["label"],
                      "allele": lab["allele"], "fragment": lab["fragment"]}
        beats.append({"type": "split", "epoch": int(ep), "node_id": nid,
                      "left": [group_labels[i] for i in S1[:5]],
                      "right": [group_labels[i] for i in S2[:5]],
                      "n_members": len(S1) + len(S2),
                      "clusters": [c["cluster"] for c in resp],
                      "shares": [round(c["share"], 3) for c in resp],
                      "passed": faith["passed"]})
        nd._tid = nid  # noqa: SLF001  (stash for the figure)

    visit(root)
    beats.sort(key=lambda b: b["epoch"])

    # tree.json
    with open(os.path.join(out_dir, "tree.json"), "w") as fh:
        json.dump({"n_leaves": n, "beats": beats, "nodes": list(nodes.values())},
                  fh, indent=2)
    # class_map.csv (group index -> label)
    import csv
    with open(os.path.join(out_dir, "class_map.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["group_index", "group_id", "group_label"])
        for i, g in enumerate(groups):
            w.writerow([i, g, group_labels[i]])
    # node_faithfulness.csv
    with open(os.path.join(out_dir, "node_faithfulness.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_id", "split_epoch", "attributed_clusters", "n_ablated", "passed",
                    "sep_baseline", "sep_after_ablation", "drop", "ctrl_drop"])
        for nd in nodes.values():
            f = nd["faithfulness"]
            w.writerow([nd["node_id"], nd["split_epoch"],
                        "|".join(str(c) for c in f["attributed_clusters"]), f["n_ablated"],
                        f["passed"], f["sep_baseline"], f["sep_after_ablation"], f["drop"],
                        f["ctrl_drop"]])
    # tree_story.md
    _write_tree_story(os.path.join(out_dir, "tree_story.md"), beats, nodes, run_dir)
    # subtrees/index.json
    _write_subtrees(os.path.join(out_dir, "subtrees"), leaf_order, groups, group_labels, block)

    return {"Z": Z, "leaf_order": leaf_order, "groups": groups,
            "group_labels": group_labels, "nodes": nodes, "root": root, "G": G,
            "epochs": epochs, "beats": beats}


def _write_tree_story(path, beats, nodes, run_dir):
    parts = os.path.normpath(run_dir).split(os.sep)
    model = parts[-5] if len(parts) >= 5 else "the model"
    by_epoch = defaultdict(list)
    for b in beats:
        by_epoch[b["epoch"]].append(b)
    lines = [f"# Model-level group-separation story ({model})", ""]
    lines.append("Read from the group separation tree: over training the model's explanation "
                 "pulls the TCR-XAI sequence groups apart, each split driven by residue "
                 "clusters labelled by the structural interface.\n")
    for ep in sorted(by_epoch):
        bl = by_epoch[ep]
        lines.append(f"## ~epoch {ep} ({len(bl)} splits)\n")
        for b in bl:
            mark = "✓" if b["passed"] else "✗"
            nd = nodes[b["node_id"]]
            clus = ", ".join(f"C{c} ({s:.0%})" for c, s in zip(b["clusters"], b["shares"]))
            lines.append(f"- {{{', '.join(b['left'])}}} split from "
                         f"{{{', '.join(b['right'])}}} via {clus} [{nd['label']}] {mark}")
        lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def _write_subtrees(sub_dir, leaf_order, groups, group_labels, block):
    os.makedirs(sub_dir, exist_ok=True)
    blocks = [leaf_order[i:i + block] for i in range(0, len(leaf_order), block)]
    if len(blocks) >= 2 and len(blocks[-1]) < max(3, block // 2):
        blocks[-2] += blocks[-1]; blocks = blocks[:-1]
    index = {"n_subtrees": len(blocks), "block": block, "subtrees": []}
    for k, blk in enumerate(blocks):
        index["subtrees"].append({
            "subtree_id": k, "n_groups": len(blk),
            "group_indices": [int(i) for i in blk],
            "group_labels": [group_labels[i] for i in blk]})
    with open(os.path.join(sub_dir, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    return index
