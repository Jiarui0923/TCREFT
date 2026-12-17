"""Figures for the TCR-XAI benchmark.

Imports matplotlib, so it is loaded on demand rather than by the package
__init__.
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from .metrics import smooth

CONTACT_CMAP = "magma_r"
IMPORTANCE_CMAP = "viridis"


def _labels(benchmark, sample, region_a, region_b, axis):
    try:
        return [l.split(":")[-1] for l in
                benchmark.residue_labels(sample, region_a, region_b, axis)]
    except KeyError:
        return None


def plot_contact_map(benchmark, sample, region_a="CDR3a", region_b="peptide",
                     metric="nearest", ax=None, vmax=12.0, annotate=5.0):
    """One contact map, with close pairs labelled by distance.

    The colour scale is fixed by ``vmax`` rather than to each map's own range,
    so panels stay comparable and a non-contacting pair reads as dark rather
    than being stretched to look like a contact.
    """
    matrix = benchmark.contact_map(sample, region_a, region_b, metric)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.42 * matrix.shape[1] + 3,
                                      0.34 * matrix.shape[0] + 2))

    image = ax.imshow(matrix, cmap=CONTACT_CMAP, vmin=0, vmax=vmax,
                      interpolation="nearest", aspect="auto")
    rows = _labels(benchmark, sample, region_a, region_b, "rows")
    cols = _labels(benchmark, sample, region_a, region_b, "cols")

    def ticks(labels, limit=40):
        # a peptide-against-MHC map is 274 columns wide; labelling every one
        # squeezes the axes to nothing, so long axes get a thinned subset
        if not labels:
            return [], []
        step = max(1, int(np.ceil(len(labels) / float(limit))))
        positions = list(range(0, len(labels), step))
        return positions, [labels[p] for p in positions]

    if rows:
        positions, text = ticks(rows)
        ax.set_yticks(positions)
        ax.set_yticklabels(text, fontsize=6)
    if cols:
        positions, text = ticks(cols)
        ax.set_xticks(positions)
        ax.set_xticklabels(text, fontsize=6, rotation=90)
    ax.set_ylabel(region_a, fontsize=9)
    ax.set_xlabel(region_b, fontsize=9)

    closest = np.nanmin(matrix) if np.isfinite(matrix).any() else np.nan
    title = "{}  {} to {}  ({})".format(
        benchmark[sample]["sample_id"], region_a, region_b, metric)
    if np.isfinite(closest) and closest > annotate:
        title += u"\nno contact — closest {:.1f} Å".format(closest)
    ax.set_title(title, fontsize=9)

    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value) and value <= annotate:
                    ax.text(j, i, "{:.1f}".format(value), ha="center",
                            va="center", fontsize=5, color="white")
    bar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label(u"distance (Å)", fontsize=8)
    bar.ax.tick_params(labelsize=6)
    return ax


def plot_importance(benchmark, sample, region="peptide", importance=None,
                    metric="nearest", ax=None, smooth_size=1,
                    smooth_method="moving_average"):
    """Ground-truth proximity and a predicted importance, over the same residues.

    The ground truth is drawn as distance on the left axis, inverted so that
    "closer" points upward and the two curves can be read together. Passing
    ``importance=None`` plots only the ground truth, which is the quickest
    check that a prediction is aligned to the right residues.
    """
    position = benchmark.folder_names.index(benchmark[sample]["folder_name"])
    truth = benchmark.ground_truth(region, metric=metric)[position]
    if truth.size == 0:
        raise ValueError("no ground truth for {} in {}".format(region, sample))

    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 0.4 * truth.size), 3.2))

    x = np.arange(truth.size)
    ax.plot(x, truth, color="#4C72B0", marker="o", markersize=3,
            label=u"ground truth: distance to partner (Å)")
    ax.invert_yaxis()
    ax.set_ylabel(u"distance (Å)  — closer is up", fontsize=8, color="#4C72B0")
    ax.tick_params(axis="y", labelcolor="#4C72B0", labelsize=7)
    ax.set_xlabel("{} residue index".format(region), fontsize=9)
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top"]].set_visible(False)

    if importance is not None:
        values = np.asarray(importance, dtype=float).ravel()[:truth.size]
        values = smooth(values, smooth_size, smooth_method)
        twin = ax.twinx()
        twin.plot(np.arange(values.size), values, color="#C44E52",
                  marker="s", markersize=3, label="predicted importance")
        twin.set_ylabel("importance", fontsize=8, color="#C44E52")
        twin.tick_params(axis="y", labelcolor="#C44E52", labelsize=7)
        twin.spines[["top"]].set_visible(False)

    sequence = benchmark[sample].get("{}_seq".format(
        {"peptide": "peptide", "CDR3a": "cdr3a", "CDR3b": "cdr3b"}.get(
            region, region.lower())), "")
    if isinstance(sequence, str) and len(sequence) == truth.size:
        ax.set_xticklabels(list(sequence), fontsize=7)
    ax.set_title("{}  {}".format(benchmark[sample]["sample_id"], region),
                 fontsize=10)
    return ax


DEFAULT_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
    "tcrxai_benchmark", "pdb")

RCSB_URL = "https://files.rcsb.org/download/{pdb}.{ext}"

# The benchmark renames chains to A-E; samples.csv carries the deposition's own
# ids, which is what a downloaded file uses.
CHAIN_COLUMN = {
    "A": "chain_alpha", "B": "chain_beta", "C": "chain_peptide",
    "D": "chain_mhc_a", "E": "chain_mhc_b",
}
REGION_CHAIN = {
    "peptide": "C",
    "CDR1a": "A", "CDR2a": "A", "CDR3a": "A",
    "CDR1b": "B", "CDR2b": "B", "CDR3b": "B",
    "MHC_A": "D", "MHC_B": "E",
    "MHC_G_ALPHA1": "D", "MHC_G_ALPHA2": "D",
    "MHC_ALPHA2": "D", "MHC_G_BETA1": "E",
}


def fetch_structure(pdb_id, cache_dir=None, timeout=30):
    """Download a deposited structure from RCSB, caching it on disk.

    The release stores distances, not coordinates, so the 3-D panel needs the
    original entry. It is fetched by its PDB id rather than looked for at a
    guessed path, which keeps the release self-contained. A few large entries
    have no legacy PDB file, so mmCIF is tried second.

    Returns the local path, or None if the entry could not be retrieved.
    """
    from urllib.request import urlopen
    from urllib.error import URLError, HTTPError

    pdb_id = str(pdb_id).lower()
    cache_dir = cache_dir or DEFAULT_CACHE
    os.makedirs(cache_dir, exist_ok=True)

    for extension in ("pdb", "cif"):
        path = os.path.join(cache_dir, "{}.{}".format(pdb_id, extension))
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path

    for extension in ("pdb", "cif"):
        try:
            with urlopen(RCSB_URL.format(pdb=pdb_id, ext=extension),
                         timeout=timeout) as response:
                payload = response.read().decode("utf-8", "replace")
        except (URLError, HTTPError, OSError):
            continue
        if "ATOM" not in payload and "_atom_site." not in payload:
            continue
        path = os.path.join(cache_dir, "{}.{}".format(pdb_id, extension))
        with open(path, "w") as handle:
            handle.write(payload)
        return path
    return None


def _calpha_from_pdb(path, chain_id, residue_ids):
    """Ca coordinates of the named residues of one chain, in file order."""
    wanted = list(residue_ids)
    found = {}
    with open(path) as handle:
        for line in handle:
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            if line[21] != chain_id:
                continue
            if line[16] not in (" ", "A"):        # first altloc only
                continue
            key = line[22:27].strip()
            if key not in found:
                found[key] = (float(line[30:38]), float(line[38:46]),
                              float(line[46:54]))
    return found


def _calpha_from_cif(path, chain_id, residue_ids):
    """The same, from an mmCIF atom_site loop.

    Parsed directly rather than through a structure library, so the toolkit
    keeps to numpy, pandas and matplotlib.
    """
    found, columns, in_loop = {}, {}, False
    with open(path) as handle:
        for line in handle:
            if line.startswith("_atom_site."):
                columns[line.strip().split(".", 1)[1]] = len(columns)
                in_loop = True
                continue
            if in_loop:
                if line.startswith(("#", "loop_", "_")):
                    if columns:
                        break
                    continue
                fields = line.split()
                if len(fields) < len(columns):
                    continue
                def get(name, default=""):
                    index = columns.get(name)
                    return fields[index] if index is not None else default
                if get("group_PDB") != "ATOM" or get("label_atom_id") != "CA":
                    continue
                if get("auth_asym_id") != chain_id:
                    continue
                altloc = get("label_alt_id", ".")
                if altloc not in (".", "?", "A"):
                    continue
                key = get("auth_seq_id") + get("pdbx_PDB_ins_code", "").replace("?", "").replace(".", "")
                if key not in found:
                    found[key] = (float(get("Cartn_x")), float(get("Cartn_y")),
                                  float(get("Cartn_z")))
    return found


def region_backbone(benchmark, sample, region, region_a, region_b, axis,
                    cache_dir=None, structure_dir=None):
    """Ca coordinates for one region, aligned to its contact-map axis.

    Residue labels in the release carry the benchmark's A-E chain names; the
    deposition's own chain id comes from samples.csv, so the downloaded file
    can be indexed directly.
    """
    row = benchmark[sample]
    try:
        labels = benchmark.residue_labels(sample, region_a, region_b, axis)
    except KeyError:
        return None

    source_chain = row.get(CHAIN_COLUMN.get(REGION_CHAIN.get(region, "C"), ""), "")
    if not isinstance(source_chain, str) or not source_chain:
        return None

    if structure_dir:
        path = os.path.join(structure_dir, row["folder_name"], "structure.pdb")
        if not os.path.exists(path):
            return None
        # a locally built structure already uses the A-E naming
        source_chain = REGION_CHAIN.get(region, "C")
    else:
        path = fetch_structure(row["pdb_id"], cache_dir=cache_dir)
        if path is None:
            return None

    reader = _calpha_from_cif if path.endswith(".cif") else _calpha_from_pdb
    found = reader(path, source_chain, [l.split(":")[-1] for l in labels])

    coords = [found.get(l.split(":")[-1]) for l in labels]
    if any(c is None for c in coords):
        return None
    return np.asarray(coords)


def plot_case_study(benchmark, sample, importance=None, region="peptide",
                    metric="nearest", structure=True, structure_dir=None,
                    cache_dir=None, figsize=(17, 4.6)):
    """A one-complex case study.

    Three panels: the contact map that defines the ground truth, the
    ground-truth profile against the supplied importance, and a 3-D view of
    the region's backbone coloured by importance.

    Coordinates are **fetched from RCSB by PDB id** and cached, rather than
    looked for at a guessed path, so the release does not depend on sitting
    next to the pipeline that built it. Pass ``structure=False`` to skip the
    download, ``structure_dir=`` to read locally built structures instead, or
    ``cache_dir=`` to choose where downloads land. If the entry cannot be
    retrieved the figure keeps the first two panels.

    ``importance=None`` colours by the ground truth instead.
    """
    row = benchmark[sample]
    folder = row["folder_name"]
    position = benchmark.folder_names.index(folder)
    truth = benchmark.ground_truth(region, metric=metric)[position]

    partner = "CDR3a" if region == "peptide" else "peptide"
    region_a, region_b = (partner, region) if region == "peptide" else (region, partner)

    coords = None
    if structure is not False:
        axis = "cols" if region == region_b else "rows"
        coords = region_backbone(benchmark, sample, region, region_a, region_b,
                                 axis, cache_dir=cache_dir,
                                 structure_dir=structure_dir)
        if coords is not None and len(coords) != truth.size:
            coords = None          # numbering did not line up; skip the panel

    panels = 3 if coords is not None else 2
    # Spacing is set explicitly. Neither tight_layout nor constrained_layout
    # copes with a figure that mixes a 3-D axes with colorbars: both collapse
    # the panels rather than widening the figure.
    figure = plt.figure(figsize=(figsize[0] / 3.0 * panels, figsize[1]))
    figure.subplots_adjust(left=0.06, right=0.97, bottom=0.18, top=0.82,
                           wspace=0.42)

    ax1 = figure.add_subplot(1, panels, 1)
    plot_contact_map(benchmark, sample, region_a, region_b, metric, ax=ax1)

    ax2 = figure.add_subplot(1, panels, 2)
    plot_importance(benchmark, sample, region, importance, metric, ax=ax2)

    if coords is not None:
        values = (np.asarray(importance, dtype=float).ravel()[:truth.size]
                  if importance is not None else -truth)
        ax3 = figure.add_subplot(1, panels, 3, projection="3d")
        ax3.plot(coords[:, 0], coords[:, 1], coords[:, 2],
                 color="0.7", linewidth=1, zorder=1)
        points = ax3.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                             c=values, cmap=IMPORTANCE_CMAP, s=70,
                             edgecolors="white", linewidths=0.5, zorder=2)
        ax3.set_title("{} backbone, coloured by {}".format(
            region, "importance" if importance is not None else "proximity"),
            fontsize=10)
        for pane in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
            pane.set_ticklabels([])
        bar = figure.colorbar(points, ax=ax3, fraction=0.04, pad=0.02)
        bar.set_label("importance" if importance is not None
                      else u"proximity (−distance)", fontsize=8)
        bar.ax.tick_params(labelsize=6)

    figure.suptitle("{}  ({}, {})".format(
        row["sample_id"], row.get("pdb_id", ""), row.get("mhc_allele", "")),
        fontsize=12)
    return figure
