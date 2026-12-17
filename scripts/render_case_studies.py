"""Render the sample-level case-study figures for a set of samples across all pan runs."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import urllib.request

import pandas as pd

from tcreft.utils.config import load_config
from tcreft.data.tracked import load_tracked_set
from tcreft.eval.tcrxai import load_benchmark
from tcreft.eval.benchmark_perf import sample_scores_over_keys
from tcreft.plot import figures as F
from tcreft.plot.pymol_case_study import prepare_case_study
from tcreft.plot.figures import _run_label

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "figures", "case_studies")
PDB_DIR = os.path.join(OUT, "_pdb_cache")
PMOL = os.environ.get("PMOL_PYTHON", "python")
DEV = os.environ.get("DEVICE", "cuda")
SAMPLES = (os.environ.get("SAMPLES", "TCRX0100 TCRX0115 TCRX0254").replace(",", " ").split())


def _pan_runs():
    runs = []
    for d in glob.glob(os.path.join(ROOT, "runs", "*", "pan", "*", "*", "*")):
        if "_shared" in d or not os.path.isdir(os.path.join(d, "flow")):
            continue
        runs.append(d)
    return sorted(runs)


def _fetch_pdb(pdb_id):
    pdb_id = str(pdb_id).lower()
    dst = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(PDB_DIR, exist_ok=True)
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        urllib.request.urlretrieve(url, dst)
        print(f"[pdb] fetched {pdb_id}", flush=True)
        return dst
    except Exception as exc:  # noqa: BLE001
        print(f"[pdb] FAILED to fetch {pdb_id}: {exc!r}", flush=True)
        return None


def _shared_of(run_dir):
    parts = os.path.normpath(run_dir).split(os.sep)
    return os.path.join(os.sep.join(parts[:-3]), "_shared", parts[-2], parts[-1])


def main():
    cfg = load_config()
    tracked = load_tracked_set("tcrxai", cfg)
    bm = load_benchmark(cfg.path("tcrxai_labeled"))
    pep_of = {str(r["sample_id"]): str(r.get("epitope", "")) for _, r in tracked.iterrows()}
    runs = _pan_runs()
    print(f"[case-study] {len(SAMPLES)} sample(s) x {len(runs)} pan run(s)", flush=True)

    score_cache = {}

    def get_scores(run_dir, sid, keys):
        key0 = (_shared_of(run_dir), sid)
        c = score_cache.setdefault(key0, {})
        miss = [k for k in keys if k not in c]
        if miss:
            s = sample_scores_over_keys(run_dir, cfg, [sid], miss, device=DEV)
            for k in miss:
                c[k] = s.get(k, {}).get(sid)
        return {k: {sid: c.get(k)} for k in keys}

    manifest = []
    for sid in SAMPLES:
        pep = pep_of.get(sid, "")
        sdir = os.path.join(OUT, f"{sid}_{pep}")
        os.makedirs(sdir, exist_ok=True)
        for run_dir in runs:
            parts = os.path.normpath(run_dir).split(os.sep)
            model, method, seed = parts[-5], parts[-3], parts[-2]
            tag = f"{model}__{method}__seed{seed}"
            try:
                keys = F.change_epoch_keys(os.path.join(run_dir, "flow"), tracked, sid,
                                           n_changepoints=6)
                scores = get_scores(run_dir, sid, keys)
                title = f"{_run_label(model, method, 'pan')}   {sid}   {pep}"
                data = prepare_case_study(os.path.join(run_dir, "flow"), tracked, bm, sid,
                                          scores_by_key=scores, n_changepoints=6, title=title,
                                          model_name=_run_label(model, method, "pan"))
                pdb = _fetch_pdb(data["pdb_id"])
                if pdb is None:
                    print(f"[skip] {sid} {tag}: no PDB {data['pdb_id']}", flush=True)
                    continue
                dj = os.path.join(sdir, f"{tag}.json")
                with open(dj, "w") as fh:
                    json.dump(data, fh)
                manifest.append((dj, pdb, os.path.join(sdir, f"{tag}.png")))
                print(f"[prep] {sid} {tag}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL prep] {sid} {tag}: {exc!r}", flush=True)

    print(f"\n[phase1 done] {len(manifest)} JSONs; rendering with PyMOL ...", flush=True)
    ok = 0
    for dj, pdb, out in manifest:
        try:
            subprocess.run([PMOL, "-m", "tcreft.plot.pymol_case_study", dj, pdb, out],
                           check=True, capture_output=True)
            ok += 1
            print(f"[render] {out}", flush=True)
        except subprocess.CalledProcessError as exc:
            print(f"[FAIL render] {out}: {exc.stderr.decode()[-300:]}", flush=True)
    print(f"\n[done] rendered {ok}/{len(manifest)}", flush=True)
    return 0 if ok == len(manifest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
