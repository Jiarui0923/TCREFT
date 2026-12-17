# Explainability from Training with Applications to TCR-Epitope Prediction

Deep learning models have achieved strong performance in artificial intelligence for science, yet their black-box nature limits our understanding of how they learn scientific tasks. Existing methods for interpretability provide limited insight into how models organize evidence and evolve during learning. We introduce explainability from training (EFT), a model-agnostic paradigm that traces model interpretation during training to explain why models rely on specific features and how they organize these features as predictive evidence. We apply EFT to four state-of-the-art T cell receptor (TCR)-epitope prediction models, TCR-SRIM, TULIP, MixTCRpred, and NetTCR-2.2, spanning post-hoc and interpret-by-design approaches as well as transformers and CNNs. To investigate how structural information affects model explanations, we introduce a benchmark, TCR-XAI2, containing 388 unique experimentally resolved TCR-epitope structures, complemented by structures predicted using AlphaFold3, Boltz-2, TCRModel2, tFold-TCR, and OpenFold3. Using EFT with TCR-XAI2, we demonstrate that (1) CNN and transformer models exhibit distinct learning trajectories; (2) TCR α and β evidence can conflict during learning, limiting the benefits of jointly modeling both chains, while MHC information mitigates this; and (3) real versus predicted structural data for TCR-epitope prediction exhibits distinct TCR and peptide feature preferences as well as differing trajectories of model certainty.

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
