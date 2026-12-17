# EFT: Explanation from Training

Code for *Explainability from Training with Applications to TCR-Epitope Prediction*.
EFT tracks how a model's interpretation evolves over training and organizes per-residue
importance trajectories into cluster-level learning explanations. Applied to four TCR-epitope
models (TCR-SRIM, TULIP, MixTCRpred, NetTCR-2.2) on the TCR-XAI2 benchmark.
Predicted structures of TCR-XAI2 are not provided due to the file size limits.

## Setup

```bash
pip install -e .                 # the tcreft package + deps
./setup_models.sh                # clone the four models + QCAI + InterPLM into models/
```

Two Python environments are used by the shell scripts: the model env (`PYTHON`, default a conda
`tcr` env) and a PyMOL env (`PMOL_PYTHON`) for the structural case-study render. Override both via
env vars.

## Data

- `TCR-XAI2/` — the benchmark, shipped here: base release + per-residue structure labels
  (`20260908/`) and predicted-structure releases (`20260908_predicted/`, one folder per predictor).
- Model training corpora (IMMREP, TULIP VDJ, ...) are **not** shipped; set `paths.data_store` in
  `config.yaml` to your copy.

## Experiments

Each script writes under `runs/` (or `runs_srim/`) and `figures/`. Scripts self-detach and log;
pass `FOREGROUND=1` to run attached, `DRY_RUN=1` to preview.

| Script | What it does | Paper |
|---|---|---|
| `run.sh` | Train MixTCRpred, NetTCR-2.2, TULIP (MHC/NoMHC) with EFT tracking (`configs/train/`) | 3.3 |
| `run_srim.sh` | Train TCR-SRIM, incl. structure regularization on experimental/predicted structures, and evaluate on the test split (`configs/train_srim/`) | §3.5 |
| `run_pcluster.sh` | Cluster-timeline (pcluster) figures — learning trajectories per model | Fig 2-4 |
| `run_brhr_abp.sh` | BRHR@.25 evolution for CDR3a/CDR3b/peptide with chain correlation | Fig 5-6 |
| `run_case_study.sh` | Per-sample case studies rendered on the crystal structure (PyMOL) | Fig 3 |

The `scripts/srim/` helpers (train/test split, reg-JSON build, difference figure, per-run eval) are
called by `run_srim.sh`; `scripts/render_case_studies.py` by `run_case_study.sh`.
