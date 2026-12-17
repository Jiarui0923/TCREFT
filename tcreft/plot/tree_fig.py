"""Render the group separation tree."""
from __future__ import annotations

import os

import numpy as np


def _leaves(nd):
    if nd.is_leaf():
        return [nd.id]
    return _leaves(nd.left) + _leaves(nd.right)


def _induced(nd, leafset):
    """Prune a ClusterNode tree to only the leaves in `leafset` (collapsing single-child nodes)."""
    if nd.is_leaf():
        return nd if nd.id in leafset else None
    lft = _induced(nd.left, leafset)
    rgt = _induced(nd.right, leafset)
    if lft and rgt:
        import copy
        m = copy.copy(nd); m.left = lft; m.right = rgt
        return m
    return lft or rgt


def _layout(nd, nodes, xcounter, pos):
    """Assign x (leaf order) and y (split epoch) to every node; fill `pos[id]=(x,y,is_leaf)`."""
    if nd.is_leaf():
        x = xcounter[0]; xcounter[0] += 1
        pos[("leaf", nd.id)] = (x, 0.0)
        return x
    xl = _layout(nd.left, nodes, xcounter, pos)
    xr = _layout(nd.right, nodes, xcounter, pos)
    x = 0.5 * (xl + xr)
    tid = getattr(nd, "_tid", None)
    y = float(nodes[tid]["split_epoch"]) if tid in nodes else 1.0
    pos[("node", id(nd))] = (x, y, nd, xl, xr)
    return x


def _draw(root, nodes, group_labels, thumbs_dir, out_base, annotate="all", leaf_labels=True,
          title="", also_pdf=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    pos = {}
    xcounter = [0]
    _layout(root, nodes, xcounter, pos)
    n_leaves = xcounter[0]
    internal = [v for k, v in pos.items() if k[0] == "node"]
    ymax = max((v[1] for v in internal), default=1.0)

    fig, ax = plt.subplots(figsize=(max(6, 0.16 * n_leaves + 2), 6))
    # connectors: vertical from each child to parent y, horizontal joining children
    childy = {}
    for (x, y, nd, xl, xr) in internal:
        for child, xc in ((nd.left, xl), (nd.right, xr)):
            if child.is_leaf():
                cy = 0.0
            else:
                cy = float(nodes[getattr(child, "_tid")]["split_epoch"]) \
                    if getattr(child, "_tid", None) in nodes else 0.0
            ax.plot([xc, xc], [cy, y], color="0.6", linewidth=0.7, zorder=1)
        ax.plot([xl, xr], [y, y], color="0.6", linewidth=0.7, zorder=1)

    # rank splits for annotation
    order = sorted(internal, key=lambda v: (nodes[getattr(v[2], "_tid")]["faithfulness"]["drop"]),
                   reverse=True)
    show = order if annotate == "all" else (order[:int(annotate)] if annotate != "none" else [])
    for (x, y, nd, xl, xr) in show:
        rec = nodes[getattr(nd, "_tid")]
        col = "#08519C" if rec["faithfulness"]["passed"] else "#999999"
        ax.scatter([x], [y], s=14, color=col, zorder=3)
        ax.text(x, y + ymax * 0.012, rec["label"], fontsize=5.5, ha="center", va="bottom",
                rotation=0, color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        resp = rec.get("responsible_clusters") or []
        if resp:
            tp = os.path.join(thumbs_dir, f"cluster_{resp[0]['cluster']}.png")
            if os.path.exists(tp):
                try:
                    im = OffsetImage(plt.imread(tp), zoom=0.16)
                    ax.add_artist(AnnotationBbox(im, (x, y), frameon=False,
                                                 box_alignment=(0.5, 1.25), zorder=4))
                except Exception:  # noqa: BLE001
                    pass
    if leaf_labels:
        for (kind, lid), v in pos.items():
            if kind != "leaf":
                continue
            lab = group_labels[lid] if lid < len(group_labels) else str(lid)
            ax.text(v[0], -ymax * 0.02, lab, rotation=90, ha="center", va="top",
                    fontsize=4 if n_leaves > 60 else 6)
    ax.set_ylabel("split epoch"); ax.set_xticks([])
    ax.set_ylim(-ymax * 0.12, ymax * 1.12); ax.set_xlim(-1, n_leaves)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_base + ".svg")
    fig.savefig(out_base + ".png", dpi=150)
    if also_pdf:
        fig.savefig(out_base + ".pdf")
    plt.close(fig)


def build_tree_figures(tree, thumbs_dir, out_dir, top_n=20, block_leaf_labels=True,
                       title=""):
    """Write tree_full, tree (top splits), and per-subtree figures from a `build_sep_tree` result."""
    root, nodes, glabels = tree["root"], tree["nodes"], tree["group_labels"]
    # full tree: all leaves labelled, all splits marked (no per-split text to avoid clutter)
    _draw(root, nodes, glabels, thumbs_dir, os.path.join(out_dir, "tree_full"),
          annotate="none", leaf_labels=True, title=f"{title} (full)")
    # pruned view: annotate the top splits with labels + thumbnails
    _draw(root, nodes, glabels, thumbs_dir, os.path.join(out_dir, "tree"),
          annotate=top_n, leaf_labels=(len(_leaves(root)) <= 60), title=title)
    # subtrees
    sub_index = os.path.join(out_dir, "subtrees", "index.json")
    if os.path.exists(sub_index):
        import json
        idx = json.load(open(sub_index))
        for st in idx["subtrees"]:
            leafset = set(st["group_indices"])
            ind = _induced(root, leafset)
            if ind is None or ind.is_leaf():
                continue
            sd = os.path.join(out_dir, "subtrees", f"subtree_{st['subtree_id']:02d}")
            os.makedirs(sd, exist_ok=True)
            _draw(ind, nodes, glabels, thumbs_dir, os.path.join(sd, "tree"),
                  annotate="all", leaf_labels=True,
                  title=f"subtree {st['subtree_id']:02d}")
    return out_dir
