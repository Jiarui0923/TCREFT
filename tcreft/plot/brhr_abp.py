"""Render the alpha-beta BRHR figure for finished runs."""
from __future__ import annotations

import glob
import os

from .figures import plot_brhr_change


def render_run(brhr_csv, out_dir=None, top_fraction=0.25):
    """Write `brhr_abp_{nearest,ca}.{png,pdf,svg}` for one run's brhr.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = os.path.dirname(os.path.abspath(brhr_csv))
    out_dir = out_dir or os.path.join(run_dir, "brhr_abp")
    os.makedirs(out_dir, exist_ok=True)
    for contact in ("nearest", "ca"):
        fig = plot_brhr_change(brhr_csv, contact=contact, top_fraction=top_fraction)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(out_dir, f"brhr_abp_{contact}.{ext}"),
                        dpi=150 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
    return out_dir


def find_pan_brhr(runs_root, seeds=("0", "1", "2")):
    """Every pan run's brhr.csv (runs/{model}/pan/{method}/{seed}/{dt}/brhr.csv) for the seeds."""
    want = {str(s) for s in seeds}
    out = []
    for csv in glob.glob(os.path.join(runs_root, "*", "pan", "*", "*", "*", "brhr.csv")):
        parts = os.path.normpath(csv).split(os.sep)
        if parts[-3] in want:  # {seed}
            out.append(csv)
    return sorted(out)


if __name__ == "__main__":
    import argparse

    from ..utils.config import load_config

    ap = argparse.ArgumentParser(description="Alpha-beta BRHR figures for finished pan runs.")
    ap.add_argument("--brhr", default=None, help="a single run's brhr.csv")
    ap.add_argument("--all-pan", action="store_true", help="sweep every pan run's brhr.csv")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    cfg = load_config()
    seeds = tuple(s.strip() for s in args.seeds.split(",") if s.strip())
    csvs = ([os.path.abspath(args.brhr)] if args.brhr
            else find_pan_brhr(cfg.path("runs"), seeds))
    print(f"[brhr-abp] {len(csvs)} run(s); seeds={list(seeds)}", flush=True)
    for c in csvs:
        try:
            out = render_run(c)
            print(f"  {c} -> {out}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {c}: FAILED {exc!r}", flush=True)
