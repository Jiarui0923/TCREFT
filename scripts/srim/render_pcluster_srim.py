"""Re-render the pcluster timeline for every runs_srim TCR-SRIM run, against the REAL test split."""
from __future__ import annotations

import glob
import os
import types

from tcreft.utils.config import load_config
from tcreft.main import cmd_story

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_DIR = os.path.join(ROOT, "configs", "train_srim")


def _config_for(method, seed):
    """The train_srim config for a runs_srim (method, seed): predictors map by name, and the
    experimental `tcrsrim_contactmap` runs map to the combined `tcrsrim_structreg` config."""
    src = method[len("tcrsrim_"):] if method.startswith("tcrsrim_") else method
    stem = "tcrsrim_structreg" if src == "contactmap" else f"tcrsrim_{src}"
    return os.path.join(CFG_DIR, f"{stem}_pan_{seed}.yaml")


def main():
    runs = sorted(d for d in glob.glob(os.path.join(ROOT, "runs_srim", "tcr-srim", "pan", "*", "*", "*"))
                  if os.path.isdir(os.path.join(d, "flow")))
    print(f"[srim-pcluster] {len(runs)} run(s)", flush=True)
    status = 0
    for run in runs:
        parts = os.path.normpath(run).split(os.sep)
        method, seed = parts[-3], parts[-2]
        cfg_path = _config_for(method, seed)
        if not os.path.exists(cfg_path):
            print(f"  [skip] {method}/{seed}: no config {cfg_path}", flush=True)
            status = 1
            continue
        try:
            cfg = load_config(experiment=cfg_path)  # test-split + runs_srim paths
            args = types.SimpleNamespace(run=run, all_runs=False, version="real",
                                         label_mode="auto", parts="pcluster",
                                         top_examples=5, base=None)
            cmd_story(cfg, args)
            print(f"  [ok] {method}/{seed}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {method}/{seed}: {exc!r}", flush=True)
            status = 1
    print(f"[srim-pcluster] done (status {status})", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
