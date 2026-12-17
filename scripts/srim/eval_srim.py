"""Evaluate one runs_srim TCR-SRIM run on the TEST split: pcluster figures + BRHR figure."""
from __future__ import annotations

import os
import sys
import types

from tcreft.utils.config import load_config


def main():
    config, run = sys.argv[1], os.path.abspath(sys.argv[2])
    cfg = load_config(experiment=config)  # merges the test-split + runs_srim paths

    # pcluster on version "real" so labels come from the real test structures, not predicted ones.
    from tcreft.main import cmd_story
    args = types.SimpleNamespace(run=run, all_runs=False, version="real",
                                 label_mode="auto", parts="pcluster", top_examples=5, base=None)
    try:
        cmd_story(cfg, args)
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] pcluster failed: {exc!r}", flush=True)

    from tcreft.plot.brhr_abp import render_run
    bcsv = os.path.join(run, "brhr.csv")
    if os.path.exists(bcsv):
        try:
            render_run(bcsv)
            print(f"[eval] BRHR figure -> {run}/brhr_abp", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[eval] BRHR figure failed: {exc!r}", flush=True)
    else:
        print(f"[eval] no brhr.csv at {bcsv}", flush=True)
    print(f"[eval] done {run}", flush=True)


if __name__ == "__main__":
    main()
