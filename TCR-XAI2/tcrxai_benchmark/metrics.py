"""Interpretability metrics for the TCR-XAI benchmark.

The headline metric is BRHR, the Binding Region Hit Rate introduced in
QCAI (https://github.com/Jiarui0923/QCAI): of the residues a method scores
highest, what fraction actually sit in the binding region?

This module imports only numpy and pandas, so metrics can be run without
matplotlib installed.
"""

import numpy as np
import pandas as pd

DEFAULT_TOP_FRACTION = np.arange(0.25, 0.80, 0.05)

# Absolute cutoffs that mark a contact under each map type. They differ because
# a side chain reaches further than its backbone, so the same interface is
# about 5 A by nearest atom and about 8 A by CA.
NEAREST_CONTACT_ANGSTROM = 5.0
CA_CONTACT_ANGSTROM = 8.0

SMOOTH_METHODS = ("moving_average", "gaussian", "triangular", "none")


# --------------------------------------------------------------------------
# smoothing
# --------------------------------------------------------------------------

def smoothing_kernel(size, method="moving_average"):
    """A normalised 1-D kernel of the requested size and shape."""
    if method not in SMOOTH_METHODS:
        raise ValueError("method must be one of {}".format(SMOOTH_METHODS))
    size = int(size)
    if method == "none" or size <= 1:
        return np.ones(1)
    if method == "moving_average":
        kernel = np.ones(size)
    elif method == "triangular":
        kernel = np.bartlett(size + 2)[1:-1]
        if not kernel.any():
            kernel = np.ones(size)
    else:  # gaussian, with the window covering about +/- 2 sigma
        sigma = max(size / 4.0, 1e-6)
        positions = np.arange(size) - (size - 1) / 2.0
        kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    return kernel / kernel.sum()


def smooth(x, size=3, method="moving_average"):
    """Smooth an importance vector along the sequence.

    Neighbouring residues share binding surface, so a little smoothing makes
    per-residue scores comparable between methods with different sharpness.
    ``size=1`` or ``method="none"`` leaves the input untouched. QCAI's original
    is the default: a moving average of width 3.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return x
    kernel = smoothing_kernel(size, method)
    if kernel.size <= 1:
        return x
    return np.convolve(x, kernel, mode="same")


# --------------------------------------------------------------------------
# BRHR
# --------------------------------------------------------------------------

def _as_vectors(values):
    """Accept a list of 1-D arrays, or a padded 2-D array, and normalise it."""
    if isinstance(values, np.ndarray) and values.ndim == 2:
        return [np.asarray(row, dtype=float) for row in values]
    return [np.asarray(v, dtype=float).ravel() for v in values]


def _pair_up(y_true, y_score):
    """Align predictions to ground truth, truncating overlong predictions.

    A model padded to a fixed width still scores: only the first len(gt)
    positions are read, which is what QCAI's benchmark fetch() does.
    """
    truths, scores = _as_vectors(y_true), _as_vectors(y_score)
    if len(truths) != len(scores):
        raise ValueError(
            "got {} ground-truth vectors but {} prediction vectors".format(
                len(truths), len(scores)))
    pairs = []
    for truth, score in zip(truths, scores):
        if truth.size == 0:
            continue
        if score.size < truth.size:
            raise ValueError(
                "prediction of length {} is shorter than its ground truth "
                "of length {}".format(score.size, truth.size))
        pairs.append((truth, score[:truth.size]))
    return pairs


def _hit_rate(truth, score, fraction, distance_threshold):
    """Fraction of the top-scored residues that lie in the binding region."""
    n = truth.size
    take = int(np.ceil(fraction * n))
    if take <= 0:
        return np.nan
    order = np.argsort(score)[::-1][:take]

    if distance_threshold is None:
        # the published definition: the binding region is the closest
        # `fraction` of residues, so the metric is scale free
        cutoff = np.nanquantile(truth, 1.0 - fraction)
        return float(np.mean(truth[order] < cutoff))
    return float(np.mean(truth[order] <= distance_threshold))


def brhr(y_true, y_score, top_fraction=DEFAULT_TOP_FRACTION,
         distance_threshold=None, smooth_size=3,
         smooth_method="moving_average", return_std=False):
    """Binding Region Hit Rate.

    Of the residues a method ranks highest, how many are really at the binding
    interface? Scored per sample and averaged.

    Parameters
    ----------
    y_true : list of 1-D arrays
        Ground-truth distances in angstrom, straight from
        ``TCRXAIBenchmark.ground_truth``. Smaller means more important.
    y_score : list of 1-D arrays, or 2-D array
        Predicted importance, larger meaning more important. Vectors longer
        than the ground truth are truncated.
    top_fraction : float or sequence of float
        The fraction of residues taken as "predicted important".
    distance_threshold : float, optional
        If given, the binding region is every residue within this many
        angstrom. If left None the published quantile definition is used, in
        which the binding region is the closest ``top_fraction`` of residues.
    smooth_size, smooth_method :
        Kernel applied to each prediction first. See :func:`smooth`.
    return_std : bool
        Also return the spread across samples.

    Returns
    -------
    float, or ndarray when several thresholds are given. With
    ``return_std=True``, a ``(score, std)`` pair of the same shape.
    """
    pairs = _pair_up(y_true, y_score)
    if not pairs:
        raise ValueError("no samples with a non-empty ground truth")

    smoothed = [(truth, smooth(score, smooth_size, smooth_method))
                for truth, score in pairs]

    scalar = np.isscalar(top_fraction)
    fractions = np.atleast_1d(np.asarray(top_fraction, dtype=float))

    means, deviations = [], []
    for fraction in fractions:
        per_sample = [_hit_rate(truth, score, fraction, distance_threshold)
                      for truth, score in smoothed]
        per_sample = np.asarray(per_sample, dtype=float)
        means.append(float(np.nanmean(per_sample)))
        deviations.append(float(np.nanstd(per_sample)))

    means = np.asarray(means)
    deviations = np.asarray(deviations)
    if scalar:
        means, deviations = float(means[0]), float(deviations[0])
    return (means, deviations) if return_std else means


def nbrhr(benchmark, y_score, region="peptide", distance_threshold=None,
          **kwargs):
    """BRHR against the **nearest-atom** contact map.

    Side-chain aware, so it reflects the chemistry of the interface.
    ``distance_threshold="auto"`` uses 5 A, the nearest-atom contact distance;
    a number uses that value; None keeps the published quantile definition.
    """
    if distance_threshold == "auto":
        distance_threshold = NEAREST_CONTACT_ANGSTROM
    y_true = benchmark.ground_truth(region, metric="nearest")
    return brhr(y_true, y_score, distance_threshold=distance_threshold, **kwargs)


def abrhr(benchmark, y_score, region="peptide", distance_threshold=None,
          **kwargs):
    """BRHR against the **C-alpha** contact map.

    Backbone only, so it is independent of residue type.
    ``distance_threshold="auto"`` uses 8 A, the usual CA contact distance; a
    number uses that value; None keeps the published quantile definition.
    """
    if distance_threshold == "auto":
        distance_threshold = CA_CONTACT_ANGSTROM
    y_true = benchmark.ground_truth(region, metric="ca")
    return brhr(y_true, y_score, distance_threshold=distance_threshold, **kwargs)


def brhr_by_group(benchmark, y_score, region="peptide", metric="nearest",
                  top_fraction=0.3, distance_threshold=None, smooth_size=3,
                  smooth_method="moving_average"):
    """BRHR computed separately for each sequence group.

    The dataset is redundant by construction - one KRAS epitope accounts for
    twenty samples - so a single global average is dominated by whichever
    epitopes were solved most often. Scoring per group shows where a method
    actually works.

    ``y_score`` must be in the same order as ``benchmark``.

    Returns a DataFrame indexed by group, with the group score, its sample
    count and its representative peptide, plus a ``macro`` row averaging the
    groups equally.
    """
    scores = _as_vectors(y_score)
    if len(scores) != len(benchmark):
        raise ValueError(
            "got {} predictions for {} samples".format(len(scores), len(benchmark)))
    truths = benchmark.ground_truth(region, metric=metric)
    frame = benchmark.dataframe

    records = []
    for group_id, positions in sorted(benchmark.groups().items()):
        usable = [p for p in positions if truths[p].size]
        if not usable:
            continue
        value = brhr([truths[p] for p in usable], [scores[p] for p in usable],
                     top_fraction=top_fraction,
                     distance_threshold=distance_threshold,
                     smooth_size=smooth_size, smooth_method=smooth_method)
        peptides = sorted(set(frame.iloc[usable]["peptide_seq"].dropna()))
        records.append({
            "group_id": group_id,
            "n_samples": len(usable),
            "brhr": float(value),
            "representative_peptide": peptides[0] if peptides else "",
            "n_distinct_peptides": len(peptides),
        })

    table = pd.DataFrame.from_records(records).set_index("group_id")
    if not table.empty:
        table.loc["macro"] = {
            "n_samples": int(table["n_samples"].sum()),
            "brhr": float(table["brhr"].mean()),
            "representative_peptide": "",
            "n_distinct_peptides": int(table["n_distinct_peptides"].sum()),
        }
    return table
