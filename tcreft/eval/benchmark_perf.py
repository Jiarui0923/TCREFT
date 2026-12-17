"""Predictive performance on the external benchmarks (IMMREP23, IMMREP25, assessment)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from ..data import get_dataset
from ..eval import performance as P

BENCHMARKS = ["immrep23", "immrep25", "assessment"]


def _final_ckpt(shared_dir, model):
    """The final stored checkpoint for a model (highest epoch), by its per-model format."""
    cdir = os.path.join(shared_dir, "checkpoints")
    pat = {"mixtcrpred": "epoch_*.ckpt", "nettcr2.2": "epoch_*.h5",
           "tulip": "epoch_*", "tcr-srim": "epoch_*.pt"}[model]
    files = sorted(glob.glob(os.path.join(cdir, pat)))
    if model == "tulip":
        files = [f for f in files if os.path.isdir(f)]
    return files[-1] if files else None


# Per-model on-disk form of one checkpoint (file extension, or "" for TULIP's HF directory).
_CKPT_EXT = {"mixtcrpred": ".ckpt", "nettcr2.2": ".h5", "tulip": "", "tcr-srim": ".pt"}


def load_model_at(model, adaptor, ckpt, device="cpu"):
    """Rebuild the model and load one specific checkpoint (per-model format)."""
    import torch

    if model == "nettcr2.2":  # Keras: build then load weights
        m = adaptor.build()
        m.load_weights(ckpt)
        return m
    if model == "tcr-srim":
        m = adaptor.build(hidden_dim=320)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        return m.to(device).eval()
    if model == "tulip":
        m = adaptor.build()
        sd = torch.load(os.path.join(ckpt, "pytorch_model.bin"), map_location=device)
        m.load_state_dict(sd, strict=False)
        return m.to(device).eval()
    if model == "mixtcrpred":
        m = adaptor.build()
        # a Lightning .ckpt carries numpy scalars; PyTorch 2.6 needs weights_only=False.
        sd = torch.load(ckpt, map_location=device, weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        m.load_state_dict(sd, strict=False)
        return m.to(device).eval()
    raise ValueError(f"unknown model {model!r}")


def load_model(model, adaptor, shared_dir, device="cpu"):
    """Rebuild the model and load its final checkpoint (per-model format)."""
    ck = _final_ckpt(shared_dir, model)
    if ck is None:
        raise FileNotFoundError(f"no final checkpoint under {shared_dir}/checkpoints")
    return load_model_at(model, adaptor, ck, device=device)


def sample_scores_over_keys(run_dir, cfg, sample_ids, keys, device="cpu"):
    """Per-sample prediction score at each checkpoint `key`, by reloading that checkpoint."""
    from ..adaptors import get_adaptor
    from ..data.tracked import load_tracked_set

    parts = os.path.normpath(run_dir).split(os.sep)
    model, _scope, _method, seed, dt = parts[-5:]
    shared_dir = os.path.join(os.sep.join(parts[:-3]), "_shared", seed, dt)
    adaptor = get_adaptor(model, cfg, **_adaptor_kwargs(shared_dir))
    tracked = load_tracked_set("tcrxai", cfg)
    want = [str(s) for s in sample_ids]
    sub = tracked[tracked["sample_id"].astype(str).isin(want)].reset_index(drop=True)
    ext = _CKPT_EXT[model]

    out = {}
    for key in keys:
        ckpt = os.path.join(shared_dir, "checkpoints", key + ext)
        if not os.path.exists(ckpt):
            continue
        m = load_model_at(model, adaptor, ckpt, device=device)
        scores = adaptor.predict(m, sub, device=device)
        out[key] = {str(sid): float(sc)
                    for sid, sc in zip(sub["sample_id"].astype(str), scores)}
    return out


def _adaptor_kwargs(shared_dir):
    """Model kwargs recorded in the run's config, so the rebuilt model matches training."""
    import yaml
    cfgp = os.path.join(shared_dir, "config.yaml")
    if os.path.exists(cfgp):
        try:
            exp = yaml.safe_load(open(cfgp)) or {}
            return (exp.get("model") or {}).get("kwargs", {}) or {}
        except Exception:  # noqa: BLE001
            return {}
    return {}


def evaluate_shared(shared_dir, cfg, device="cpu", benchmarks=BENCHMARKS):
    """Score one `_shared/{seed}` run on each benchmark; write benchmark_performance.csv."""
    from ..adaptors import get_adaptor

    parts = os.path.normpath(shared_dir).split(os.sep)
    model, scope, _sh, seed, _dt = parts[-5:]
    adaptor = get_adaptor(model, cfg, **_adaptor_kwargs(shared_dir))
    m = load_model(model, adaptor, shared_dir, device=device)

    rows = []
    for bench in benchmarks:
        rec = {"model": model, "scope": scope, "seed": seed, "benchmark": bench,
               "roc_auc": np.nan, "roc_auc_fpr01": np.nan, "accuracy": np.nan,
               "f1": np.nan, "n": 0, "n_peptides": 0, "note": ""}
        try:
            te = get_dataset(bench, cfg).test()
            if model == "tcr-srim" and te["cdr3_TRA"].notna().mean() < 0.5:
                raise ValueError("model needs an alpha chain this benchmark lacks")
            scores = adaptor.predict(m, te, device=device)
            pred = pd.DataFrame({"peptide": te["epitope"], "label": te["binder"],
                                 "score": scores}).dropna(subset=["score"])
            if pred["label"].nunique() < 2:
                raise ValueError("benchmark predictions had a single class")
            macro = P.macro_row(pred)
            rec.update({"roc_auc": macro["roc_auc"], "roc_auc_fpr01": macro["roc_auc_fpr01"],
                        "accuracy": macro["accuracy"], "f1": macro["f1"],
                        "n": int(len(pred)), "n_peptides": int(pred["peptide"].nunique())})
        except Exception as exc:  # noqa: BLE001
            rec["note"] = repr(exc)[:200]
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(shared_dir, "benchmark_performance.csv"), index=False)
    return df


def _finished_shared(runs_root, scope="pan"):
    """Every `{model}/{scope}/_shared/{seed}/{dt}` run with a checkpoints/ directory."""
    out = []
    for cdir in glob.glob(os.path.join(runs_root, "*", scope, "_shared", "*", "*",
                                       "checkpoints")):
        out.append(os.path.dirname(cdir))
    return sorted(out)


def gather(runs_root):
    """Read every `benchmark_performance.csv` under runs into one table."""
    frames = []
    for f in glob.glob(os.path.join(runs_root, "*", "*", "_shared", "*", "*",
                                    "benchmark_performance.csv")):
        try:
            frames.append(pd.read_csv(f))
        except Exception:  # noqa: BLE001
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


if __name__ == "__main__":
    import argparse

    from ..utils.config import load_config

    ap = argparse.ArgumentParser(description="External-benchmark performance for finished runs.")
    ap.add_argument("--shared", default=None, help="a single _shared/{seed}/{dt} dir")
    ap.add_argument("--all-runs", action="store_true", help="sweep every pan _shared run")
    ap.add_argument("--scope", default="pan")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = load_config()
    runs = ([os.path.abspath(args.shared)] if args.shared
            else _finished_shared(cfg.path("runs"), scope=args.scope))
    print(f"[benchmark-perf] {len(runs)} run(s)", flush=True)
    for r in runs:
        try:
            df = evaluate_shared(r, cfg, device=args.device)
            got = ", ".join(f"{row.benchmark}={row.roc_auc:.3f}"
                            for row in df.itertuples() if np.isfinite(row.roc_auc))
            print(f"  {r}: {got or 'no finite scores'}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {r}: FAILED {exc!r}", flush=True)
