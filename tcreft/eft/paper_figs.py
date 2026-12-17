"""Paper figures for the group separation tree."""
from __future__ import annotations

import os

from ..plot.tree_fig import _draw, _induced, _leaves


def _blocks(leaf_order, block):
    bl = [leaf_order[i:i + block] for i in range(0, len(leaf_order), block)]
    if len(bl) >= 2 and len(bl[-1]) < max(3, block // 2):
        bl[-2] += bl[-1]; bl = bl[:-1]
    return bl


def _subtree_md(path, name, nd, nodes, glabels, thumbs_rel="."):
    lines = [f"# Group-separation panel - `{name}`", ""]
    internal = []

    def walk(x):
        if x.is_leaf():
            return
        walk(x.left); walk(x.right)
        tid = getattr(x, "_tid", None)
        if tid in nodes:
            internal.append(nodes[tid])
    walk(nd)
    internal.sort(key=lambda r: r["split_epoch"])
    lines.append(f"Leaves: {', '.join(glabels[i] for i in _leaves(nd))}\n")
    lines.append("## Splits\n")
    for r in internal:
        mark = "✓" if r["faithfulness"]["passed"] else "✗"
        clus = ", ".join(f"C{c['cluster']} ({c['share']:.0%})"
                         for c in r.get("responsible_clusters", []))
        lines.append(f"- ~epoch {r['split_epoch']}: **{r['label']}** via {clus} {mark}")
    # cluster gallery
    used = sorted({c["cluster"] for r in internal for c in r.get("responsible_clusters", [])})
    if used:
        lines.append("\n## Cluster gallery\n")
        for c in used:
            lines.append(f"- C{c}: ![C{c}]({thumbs_rel}/cluster_{c}.png)")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def build_paper_figs(tree, thumbs_dir, out_dir, top_n=20, block=12):
    """Write paper_figs/{overview,subtree_NN}.{svg,png,pdf,md} and index.md."""
    os.makedirs(out_dir, exist_ok=True)
    root, nodes, glabels = tree["root"], tree["nodes"], tree["group_labels"]
    rel = os.path.relpath(thumbs_dir, out_dir)

    # overview: top splits of the whole tree
    _draw(root, nodes, glabels, thumbs_dir, os.path.join(out_dir, "overview"),
          annotate=top_n, leaf_labels=(len(_leaves(root)) <= 60), title="overview",
          also_pdf=True)
    _subtree_md(os.path.join(out_dir, "overview.md"), "overview", root, nodes, glabels, rel)

    blocks = _blocks(tree["leaf_order"], block)
    index = ["# Paper figure index", "",
             f"Overview + {len(blocks)} subtree panels over {len(tree['leaf_order'])} groups.",
             "", "| figure | #groups |", "|---|---|", f"| `overview` | {len(glabels)} |"]
    for k, blk in enumerate(blocks):
        ind = _induced(root, set(blk))
        if ind is None or ind.is_leaf():
            continue
        name = f"subtree_{k:02d}"
        _draw(ind, nodes, glabels, thumbs_dir, os.path.join(out_dir, name),
              annotate="all", leaf_labels=True, title=name, also_pdf=True)
        _subtree_md(os.path.join(out_dir, f"{name}.md"), name, ind, nodes, glabels, rel)
        index.append(f"| `{name}` | {len(blk)} |")
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(index) + "\n")
    return out_dir
