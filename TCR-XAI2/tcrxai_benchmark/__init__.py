"""TCR-XAI benchmark toolkit.

Read a frozen benchmark release, score interpretability methods against it,
and draw the results:

    from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr

    bm = TCRXAIBenchmark("benchmark/20260825")
    gt = bm.ground_truth("peptide")            # ground truth, per sample
    print(brhr(gt, my_importance))             # scikit-learn shaped

Plotting lives in ``tcrxai_benchmark.plotting`` and is imported on demand, so
the metrics run without matplotlib installed.
"""

from .benchmark import TCRXAIBenchmark, PARTNERS, ALIASES, METRICS
from .metrics import (
    brhr, nbrhr, abrhr, brhr_by_group,
    smooth, smoothing_kernel,
    DEFAULT_TOP_FRACTION, NEAREST_CONTACT_ANGSTROM, CA_CONTACT_ANGSTROM,
    SMOOTH_METHODS,
)

__version__ = "1.0.0"

__all__ = [
    "TCRXAIBenchmark", "PARTNERS", "ALIASES", "METRICS",
    "brhr", "nbrhr", "abrhr", "brhr_by_group",
    "smooth", "smoothing_kernel",
    "DEFAULT_TOP_FRACTION", "NEAREST_CONTACT_ANGSTROM", "CA_CONTACT_ANGSTROM",
    "SMOOTH_METHODS",
]


def __getattr__(name):
    # plotting pulls in matplotlib, so only load it if it is actually asked for
    if name in ("plotting", "plot_contact_map", "plot_importance",
                "plot_case_study"):
        from . import plotting
        return plotting if name == "plotting" else getattr(plotting, name)
    raise AttributeError(name)
