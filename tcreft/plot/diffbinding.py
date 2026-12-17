"""Differential-binding condition figure for finished runs."""
from __future__ import annotations

import os

# Buried contact-surface thresholds (Å²) splitting weak (`max`, below) from strong (`min`, above)
# binding: the peptide-MHC surface for MHC-contacting residues, the peptide-CDR3 surface for
# peptide-contacting residues.
_PEP_MHC_THR = 500
_PEP_CDR_THR = 60


def surf_conditions(regions=("CDR3a", "CDR3b")):
    """The eight surface-split conditions (per region: contact MHC / contact peptide, weak/strong)."""
    conds = []
    for region in regions:
        conds += [
            {"region": region, "labels": ["contact MHC"], "not_labels": ["contact peptide"],
             "where": {"surface": {"pair": ["peptide", "MHC"], "max": _PEP_MHC_THR}}},
            {"region": region, "labels": ["contact MHC"], "not_labels": ["contact peptide"],
             "where": {"surface": {"pair": ["peptide", "MHC"], "min": _PEP_MHC_THR}}},
            {"region": region, "labels": ["contact peptide"], "not_labels": ["contact MHC"],
             "where": {"surface": {"pair": ["peptide", region], "max": _PEP_CDR_THR}}},
            {"region": region, "labels": ["contact peptide"], "not_labels": ["contact MHC"],
             "where": {"surface": {"pair": ["peptide", region], "min": _PEP_CDR_THR}}},
        ]
    return conds


def render_run(run_dir, cfg, bm, tracked, out_dir=None, metric="mass_per_residue"):
    """Write `diffbinding.{pdf,png}` for one run into `<run>/diffbinding/`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..eval import label_brhr as LB
    from . import figures as F

    flow = os.path.join(run_dir, "flow")
    if not os.path.isdir(flow):
        raise FileNotFoundError(f"no flow/ in {run_dir}")
    tbl = LB.evaluate_conditions_over_flow(flow, tracked, bm, conditions=surf_conditions())
    fig = F.plot_surface_condition_panels(tbl, run_dir=run_dir, metric=metric)
    out_dir = out_dir or os.path.join(run_dir, "diffbinding")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"diffbinding.{ext}"),
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return out_dir


if __name__ == "__main__":
    import argparse

    from ..data.tracked import load_tracked_set
    from ..eval import tcrxai
    from ..eval.label_brhr import _finished_runs
    from ..utils.config import load_config

    ap = argparse.ArgumentParser(description="Differential-binding condition figures (real).")
    ap.add_argument("--run", default=None, help="a single run dir containing flow/")
    ap.add_argument("--all-runs", action="store_true", help="sweep every finished run")
    ap.add_argument("--force", action="store_true", help="re-render even if the pdf exists")
    args = ap.parse_args()

    cfg = load_config()
    tracked = load_tracked_set("tcrxai", cfg)
    bm = tcrxai.load_benchmark(cfg.path("tcrxai_labeled"))  # real crystal structure
    runs = ([os.path.abspath(args.run)] if args.run
            else _finished_runs(cfg.path("runs")))
    print(f"[diffbinding] {len(runs)} run(s)", flush=True)
    for r in runs:
        done = os.path.join(r, "diffbinding", "diffbinding.pdf")
        if not args.force and os.path.exists(done):
            print(f"  {r}: skip (exists)", flush=True)
            continue
        try:
            out = render_run(r, cfg, bm, tracked)
            print(f"  {r} -> {out}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {r}: FAILED {exc!r}", flush=True)
