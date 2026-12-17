"""Amino-acid sequence heatmap."""
from __future__ import annotations

import numpy as np


def render_aa_heatmap(seq, importance, ax=None, cmap="magma", title=None, vmax=None):
    """Draw a sequence as coloured per-residue cells with the AA letters on top."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    seq = str(seq)
    n = len(seq)
    imp = np.asarray(importance, dtype=float)[:n]
    if imp.size < n:
        imp = np.concatenate([imp, np.zeros(n - imp.size)])
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(1.2, 0.32 * n), 0.7))
    else:
        fig = ax.figure
    hi = float(vmax if vmax is not None else (np.nanmax(imp) if np.isfinite(imp).any() else 1.0))
    hi = hi or 1.0
    norm = colors.Normalize(vmin=0.0, vmax=hi)
    mapper = cm.ScalarMappable(norm=norm, cmap=cmap)
    for i, ch in enumerate(seq):
        c = mapper.to_rgba(max(imp[i], 0.0))
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=c))
        # readable letter: dark on light cells, light on dark cells
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        ax.text(i + 0.5, 0.5, ch, ha="center", va="center", fontsize=9,
                family="monospace", color="white" if lum < 0.5 else "black")
    ax.set_xlim(0, max(n, 1)); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=7)
    return fig


def save_thumbnail(path, seq, importance, title=None, dpi=120):
    """Render one AA-heatmap thumbnail to `path` (a cluster's representative fragment)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = render_aa_heatmap(seq, importance, title=title)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
