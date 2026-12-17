"""TCR-XAI benchmark toolkit.

Read a frozen benchmark release, score interpretability methods against it,
and draw the results:

    from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr

    bm = TCRXAIBenchmark("benchmark/20260908")
    gt = bm.ground_truth("peptide")            # ground truth, per sample
    print(brhr(gt, my_importance))             # scikit-learn shaped

Releases from 20260908 also carry per-residue interface labels, saying what
each CDR-loop and peptide residue touches:

    bm.label_vector("TCRX0001_1ao7", "peptide", "contact CDR3a")
    bm.labels.groupby("chain")["contact_mhc"].mean()

and the surface area each residue buries against each partner, in A^2:

    bm.area_vector("TCRX0001_1ao7", "peptide", "MHC")
    bm.buried_area("CDR3a")          # per sample; larger = more buried

Plotting lives in ``tcrxai_benchmark.plotting`` and is imported on demand, so
the metrics run without matplotlib installed.
"""

from .benchmark import (
    TCRXAIBenchmark, PARTNERS, ALIASES, METRICS,
    LABEL_REGIONS, LABEL_NAMES, LABEL_COLUMNS,
    CONTACT_LABEL_ANGSTROM,
    AREA_REGIONS, AREA_PARTNERS, AREA_PARTNER_NAMES, AREA_COLUMNS,
    AREA_TOTAL_NAMES, AREA_PROBE_RADIUS,
)
from .metrics import (
    brhr, nbrhr, abrhr, brhr_by_group,
    smooth, smoothing_kernel,
    DEFAULT_TOP_FRACTION, NEAREST_CONTACT_ANGSTROM, CA_CONTACT_ANGSTROM,
    SMOOTH_METHODS,
)

__version__ = "1.2.0"

__all__ = [
    "TCRXAIBenchmark", "PARTNERS", "ALIASES", "METRICS",
    "LABEL_REGIONS", "LABEL_NAMES", "LABEL_COLUMNS",
    "CONTACT_LABEL_ANGSTROM",
    "AREA_REGIONS", "AREA_PARTNERS", "AREA_PARTNER_NAMES", "AREA_COLUMNS",
    "AREA_TOTAL_NAMES", "AREA_PROBE_RADIUS",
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
