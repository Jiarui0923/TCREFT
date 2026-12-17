"""Condition-conditioned BRHR against the TCR-XAI per-residue interface labels."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ..eft.flow import REGION_SLICES, read_flow, region_mass
from . import tcrxai

_ALL_REGIONS = list(REGION_SLICES)

DEFAULT_TOP_FRACTIONS = [0.25, 0.5, 0.75]

# SASA labels: a residue "buries <partner>" when it buries > AREA_THRESHOLD against that partner.
AREA_THRESHOLD = 1.0  # angstrom squared
_AREA_LABEL_PARTNER = {"buries CDR3a": "CDR3a", "buries CDR3b": "CDR3b",
                       "buries peptide": "peptide", "buries MHC": "MHC"}
# Only CDR3a, CDR3b and the peptide carry area data (see bm.area_regions()).
_AREA_REGION_LABELS = {
    "peptide": ["buries CDR3a", "buries CDR3b", "buries MHC"],
    "CDR3a": ["buries peptide", "buries MHC"],
    "CDR3b": ["buries peptide", "buries MHC"],
}

# Labels scored in each region (contact partners + appended SASA buries labels where area exists).
REGION_LABELS = {
    "peptide": ["contact CDR1a", "contact CDR2a", "contact CDR3a", "contact CDR1b",
                "contact CDR2b", "contact CDR3b", "contact MHC", "angle peptide"],
    "CDR3a": ["contact peptide", "contact MHC", "angle CDR3a"],
    "CDR3b": ["contact peptide", "contact MHC", "angle CDR3b"],
    "CDR1a": ["contact peptide", "contact MHC"],
    "CDR2a": ["contact peptide", "contact MHC"],
    "CDR1b": ["contact peptide", "contact MHC"],
    "CDR2b": ["contact peptide", "contact MHC"],
}
for _r, _al in _AREA_REGION_LABELS.items():
    REGION_LABELS[_r] = REGION_LABELS[_r] + _al


def default_conditions(regions=None):
    """One single-label condition per applicable (region, label): the full per-chain grid."""
    out = []
    for region, labels in REGION_LABELS.items():
        if regions is not None and region not in regions:
            continue
        for lab in labels:
            out.append({"region": region, "labels": [lab], "where": {}})
    return out


# ---------------------------------------------------------------- sample selection

def _normalize_where(col, val):
    """Map a few friendly (column, value) spellings onto the release's own columns."""
    key = str(col).strip().lower()
    sval = str(val).strip()
    if key in ("mhc_class", "class", "mhc_type"):
        up = sval.upper().replace("CLASS", "").replace("MHC", "").replace("-", "").strip()
        if up in ("II", "2"):
            return "mhc_type", "class_II"
        if up in ("I", "1"):
            return "mhc_type", "class_I"
        return "mhc_type", sval
    if key in ("allele", "mhc_allele", "mhc_allele_norm"):
        norm = sval.upper()
        # insert the '*' the norm column uses: HLA-A02 -> HLA-A*02, leave HLA-A*02 as is
        if "*" not in norm and "-" in norm:
            head, _, tail = norm.partition("-")
            digits = "".join(c for c in tail if c.isdigit())
            letters = "".join(c for c in tail if not c.isdigit())
            if digits:
                norm = f"{head}-{letters}*{digits}"
        return "mhc_allele_norm", norm
    return col, sval


def _area_label_vector(bm, sample_id, region, label, thr=AREA_THRESHOLD):
    """Boolean per-residue vector for a SASA `buries <partner>` label (from the area block)."""
    partner = _AREA_LABEL_PARTNER[label]
    try:
        v = np.asarray(bm.area_vector(sample_id, region, partner), dtype=float)
    except (KeyError, AttributeError, FileNotFoundError):
        return None
    return np.nan_to_num(v) > thr


def bool_label(bm, sample_id, region, label):
    """Per-residue boolean for either a release label (`label_matrix`) or a SASA area label."""
    if label in _AREA_LABEL_PARTNER:
        v = _area_label_vector(bm, sample_id, region, label)
        if v is None:
            raise KeyError(label)
        return v
    return np.asarray(bm.label_vector(sample_id, region, label), dtype=bool)


def _contact_surface(bm, sample_id, region_a, region_b):
    """Total buried surface (Å²) between two regions, from the release's area block."""
    try:
        regions = set(bm.area_regions()); partners = set(bm.area_partners())
    except (AttributeError, FileNotFoundError):
        return float("nan")
    order = [(region_a, region_b), (region_b, region_a)]
    for reg, part in order:
        if reg in regions and part in partners:
            try:
                return float(np.nansum(bm.area_vector(sample_id, reg, part)))
            except KeyError:
                return float("nan")
    return float("nan")


def _surface_pass(bm, sample_id, spec):
    """Whether a sample's inter-region contact surface is within [min, max]."""
    pair = spec.get("pair") or []
    if len(pair) != 2:
        raise ValueError(f"surface filter needs a 2-region 'pair', got {pair!r}")
    val = _contact_surface(bm, sample_id, pair[0], pair[1])
    if not np.isfinite(val):
        return False
    lo, hi = spec.get("min"), spec.get("max")
    if lo is not None and val < lo:
        return False
    if hi is not None and val > hi:
        return False
    return True


def select_samples(bm, where):
    """The benchmark `sample_id`s passing an AND of filters, or None for all."""
    if not where:
        return None
    df = bm.dataframe
    keep = np.ones(len(df), dtype=bool)
    surface = where.get("surface")
    for col, val in where.items():
        if col == "surface":
            continue
        col, val = _normalize_where(col, val)
        if col not in df.columns:
            raise KeyError(f"unknown filter column {col!r}; have {list(df.columns)}")
        keep &= (df[col].astype(str) == str(val)).to_numpy()
    ids = set(df.loc[keep, "sample_id"].astype(str))
    if surface is not None:
        ids = {s for s in ids if _surface_pass(bm, s, surface)}
    return ids


def row_samples(att_ids, tracked):
    """The benchmark `sample_id` for each attribution row, in flow order (None if unknown)."""
    id2sample = dict(zip(tracked["track_id"].astype(int).to_numpy(),
                         tracked["sample_id"].astype(str).to_numpy()))
    return [id2sample.get(int(i)) for i in att_ids]


# ---------------------------------------------------------------- masks and scoring

def condition_mask(bm, sample_id, region, labels, not_labels=None):
    """Per-residue mask: each `labels` present AND each `not_labels` absent (all AND-ed)."""
    labels = labels or []
    not_labels = not_labels or []
    if not labels and not not_labels:
        raise ValueError("a condition needs at least one label or not_label")
    mask = None
    for lab in labels:
        v = np.asarray(bool_label(bm, sample_id, region, lab), dtype=bool)
        mask = v if mask is None else (mask & v)
    for nl in not_labels:
        v = np.asarray(bool_label(bm, sample_id, region, nl), dtype=bool)
        mask = (~v) if mask is None else (mask & ~v)
    return mask


def evaluate_conditions_area(bm, conditions):
    """Buried contact surface area (Å²) of each condition's residues, against chosen partners."""
    try:
        all_partners = list(bm.area_partners())
    except (AttributeError, FileNotFoundError) as exc:
        raise RuntimeError("this release ships no contact-area block; update it first") from exc

    rows = []
    for cond in conditions:
        region = cond["region"]
        labels = list(cond.get("labels") or [])
        not_labels = list(cond.get("not_labels") or [])
        where = cond.get("where") or {}
        partners = cond.get("partners") or [p for p in all_partners if p != region]
        cols = [bm.area_index(p) for p in partners if p in all_partners]
        keep = select_samples(bm, where)
        sids = keep if keep is not None else [str(s) for s in bm.sample_ids]

        totals, per_res, n_pos, n_samp = [], [], 0, 0
        for sid in sids:
            try:
                mask = np.asarray(condition_mask(bm, sid, region, labels, not_labels), bool)
                am = bm.area_matrix(sid, region)
            except (KeyError, ValueError):
                continue
            if not cols:
                continue
            m = mask[:len(am)]
            nr = int(m.sum())
            area = float(np.nansum(am[m][:, cols])) if nr else 0.0
            totals.append(area)
            per_res.append(area / nr if nr else np.nan)
            n_pos += nr
            n_samp += 1
        rows.append({
            "region": region, "labels": "|".join(labels), "not": "|".join(not_labels),
            "where": json.dumps(where, sort_keys=True) if where else "",
            "partners": "+".join(partners),
            "area": float(np.nanmean(totals)) if totals else np.nan,
            "area_per_residue": float(np.nanmean(per_res))
            if any(np.isfinite(per_res)) else np.nan,
            "n_samples": n_samp, "n_positive": n_pos})
    return pd.DataFrame(rows)


def _hit_rate(mask, score, fraction):
    """Of the top-`fraction` highest-scored residues, the fraction carrying the mask."""
    n = mask.size
    take = int(np.ceil(fraction * n))
    if take <= 0 or n == 0:
        return np.nan
    order = np.argsort(score)[::-1][:take]
    return float(np.mean(mask[order]))


def evaluate_condition(att, att_ids, bm, tracked, condition, top_fractions=None,
                       key="", smooth_size=3, smooth_method="moving_average"):
    """Score one condition on one checkpoint's attribution matrix `att` [N, 119]."""
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score

    if top_fractions is None:
        top_fractions = DEFAULT_TOP_FRACTIONS
    region = condition["region"]
    labels = list(condition.get("labels") or [])
    not_labels = list(condition.get("not_labels") or [])
    where = condition.get("where") or {}
    metrics = tcrxai.benchmark_metrics(bm.path)
    smooth = metrics.smooth

    s, e = REGION_SLICES[region]
    block = att[:, s:e]
    consumed = bool(np.isfinite(block).any())
    total = region_mass(att, _ALL_REGIONS)
    total = np.where(total > 0, total, np.nan)

    label_str = "|".join(labels)
    not_str = "|".join(not_labels)
    where_str = json.dumps(where, sort_keys=True) if where else ""

    def _blank():
        return [{"key": key, "region": region, "labels": label_str, "not": not_str,
                 "where": where_str, "top_fraction": tf, "hit_rate": np.nan,
                 "roc_auc": np.nan, "mass": np.nan, "mass_per_residue": np.nan,
                 "n_samples": 0, "n_positive": 0, "consumed": consumed}
                for tf in top_fractions]

    if not consumed:
        return _blank()

    keep_ids = select_samples(bm, where)
    samples = row_samples(att_ids, tracked)

    masks, preds, massvals, perres = [], [], [], []
    for i, sid in enumerate(samples):
        if sid is None or (keep_ids is not None and sid not in keep_ids):
            continue
        try:
            mask = condition_mask(bm, sid, region, labels, not_labels)
        except (KeyError, ValueError):
            continue
        p = np.asarray(block[i][:len(mask)], dtype=float)
        m = mask[:len(p)]
        if np.isfinite(total[i]):
            frac = float(np.nansum(p[m])) / total[i]
            massvals.append(frac)
            nres = int(m.sum())  # condition residues in this sample
            if nres > 0:
                perres.append(frac / nres)
        ok = np.isfinite(p)
        if ok.sum() < 2:
            continue
        p, m = p[ok], m[ok]
        if m.size == 0:
            continue
        masks.append(m)
        preds.append(smooth(p, smooth_size, smooth_method))

    mass = float(np.nanmean(massvals)) if massvals else np.nan
    mass_pr = float(np.nanmean(perres)) if perres else np.nan
    if not masks:
        return _blank()

    n_positive = int(sum(int(m.sum()) for m in masks))

    # threshold-free ROC-AUC, pooled after per-sample rank normalisation
    ys, ss = [], []
    for m, p in zip(masks, preds):
        if m.min() == m.max():
            continue  # all-label or none: undefined
        ys.append(m.astype(int))
        ss.append(rankdata(p) / len(p))
    if ys:
        auc = float(roc_auc_score(np.concatenate(ys), np.concatenate(ss)))
    else:
        auc = float("nan")

    rows = []
    for tf in top_fractions:
        hits = [_hit_rate(m, p, tf) for m, p in zip(masks, preds)]
        rows.append({"key": key, "region": region, "labels": label_str, "not": not_str,
                     "where": where_str, "top_fraction": tf,
                     "hit_rate": float(np.nanmean(hits)), "roc_auc": auc, "mass": mass,
                     "mass_per_residue": mass_pr, "n_samples": len(masks),
                     "n_positive": n_positive, "consumed": True})
    return rows


def evaluate_conditions_over_flow(flow_dir, tracked, bm, conditions=None, top_fractions=None,
                                  smooth_size=3, smooth_method="moving_average"):
    """Score every condition on every checkpoint of a run's flow. Returns the long table."""
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score

    if top_fractions is None:
        top_fractions = DEFAULT_TOP_FRACTIONS
    if conditions is None:
        conditions = default_conditions()
    keys, stacks, ids, _ = read_flow(flow_dir)
    if "attribution" not in stacks:
        raise ValueError(f"no attribution stack in {flow_dir}")
    att_stack = stacks["attribution"]  # [N, 119, T]
    metrics = tcrxai.benchmark_metrics(bm.path)
    smooth = metrics.smooth
    samples = row_samples(ids, tracked)

    # Static per-condition preparation: kept rows and their fixed residue masks.
    prepared = []
    for cond in conditions:
        region = cond["region"]
        labels = list(cond.get("labels") or [])
        not_labels = list(cond.get("not_labels") or [])
        where = cond.get("where") or {}
        keep_ids = select_samples(bm, where)
        rows = []
        for i, sid in enumerate(samples):
            if sid is None or (keep_ids is not None and sid not in keep_ids):
                continue
            try:
                mask = condition_mask(bm, sid, region, labels, not_labels)
            except (KeyError, ValueError):
                continue
            rows.append((i, np.asarray(mask, dtype=bool)))
        prepared.append({"region": region, "labels": "|".join(labels),
                         "not": "|".join(not_labels),
                         "where": json.dumps(where, sort_keys=True) if where else "",
                         "rows": rows})

    out = []
    for t, key in enumerate(keys):
        att = att_stack[:, :, t]
        total = region_mass(att, _ALL_REGIONS)
        total = np.where(total > 0, total, np.nan)
        # per (region, row) cache of the smoothed score, its top-k order and its rank-norm
        cache = {}

        def _prep(region, i, mask_len):
            ce = cache.get((region, i))
            if ce is not None:
                return ce
            s, e = REGION_SLICES[region]
            p = np.asarray(att[i, s:e][:mask_len], dtype=float)
            ok = np.isfinite(p)
            if ok.sum() < 2:
                ce = False
            else:
                sm = smooth(p[ok], smooth_size, smooth_method)
                ce = {"ok": ok, "order": np.argsort(sm)[::-1],
                      "rank": rankdata(sm) / len(sm)}
            cache[(region, i)] = ce
            return ce

        for prep in prepared:
            region, rows = prep["region"], prep["rows"]
            s, e = REGION_SLICES[region]
            consumed = bool(np.isfinite(att[:, s:e]).any())
            # attention mass on the condition residues as a fraction of the sample total;
            # `mass_per_residue` divides by the condition's residue count.
            massvals, perres = [], []
            for i, mask in rows:
                if np.isfinite(total[i]):
                    frac = float(np.nansum(att[i, s:e][:len(mask)][mask])) / total[i]
                    massvals.append(frac)
                    nres = int(mask.sum())
                    if nres > 0:
                        perres.append(frac / nres)
            mass = float(np.nanmean(massvals)) if massvals else np.nan
            mass_pr = float(np.nanmean(perres)) if perres else np.nan

            used = []  # (mask_on_ok, ce)
            for i, mask in rows:
                ce = _prep(region, i, len(mask))
                if ce is False:
                    continue
                m = mask[:len(ce["ok"])][ce["ok"]]
                if m.size:
                    used.append((m, ce))
            n_pos = int(sum(int(m.sum()) for m, _ in used))

            ys, ss = [], []
            for m, ce in used:
                if m.min() != m.max():
                    ys.append(m.astype(int)); ss.append(ce["rank"])
            auc = (float(roc_auc_score(np.concatenate(ys), np.concatenate(ss)))
                   if ys else float("nan"))

            for tf in top_fractions:
                if not used:
                    hr = np.nan
                else:
                    hits = []
                    for m, ce in used:
                        take = int(np.ceil(tf * m.size))
                        hits.append(float(np.mean(m[ce["order"][:take]])) if take else np.nan)
                    hr = float(np.nanmean(hits))
                out.append({"key": key, "region": region, "labels": prep["labels"],
                            "not": prep["not"], "where": prep["where"], "top_fraction": tf,
                            "hit_rate": hr, "roc_auc": auc, "mass": mass,
                            "mass_per_residue": mass_pr, "n_samples": len(used),
                            "n_positive": n_pos, "consumed": consumed})

    df = pd.DataFrame(out)
    df["checkpoint_order"] = df.groupby(
        ["region", "labels", "not", "where", "top_fraction"]).cumcount()
    return df


def label_brhr_csv(path, table):
    """Write (overwrite) the condition-BRHR table beside a run."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- roll-out over runs

def _predicted_benchmarks(cfg):
    """Load every predicted-structure release under `tcrxai_predicted` as name -> benchmark."""
    root = cfg.path("tcrxai_predicted")
    out = {}
    for name in sorted(os.listdir(root)):
        sub = os.path.join(root, name)
        if os.path.isdir(sub) and os.path.exists(os.path.join(sub, "contact_maps.npz")):
            out[name] = tcrxai.load_benchmark(sub)
    return out


def analyze_run(run_dir, cfg, tracked=None, conditions=None, top_fractions=None,
                predicted=True):
    """Compute and persist the condition-BRHR trajectory for one finished run."""
    from ..data.tracked import load_tracked_set

    flow_dir = os.path.join(run_dir, "flow")
    if not os.path.isdir(flow_dir):
        raise FileNotFoundError(f"no flow/ in {run_dir}")
    if tracked is None:
        tracked = load_tracked_set("tcrxai", cfg)

    written = []
    bm = tcrxai.load_benchmark(cfg.path("tcrxai_labeled"))
    table = evaluate_conditions_over_flow(flow_dir, tracked, bm, conditions, top_fractions)
    written.append(label_brhr_csv(os.path.join(run_dir, "label_brhr.csv"), table))

    if predicted:
        for name, pbm in _predicted_benchmarks(cfg).items():
            ptable = evaluate_conditions_over_flow(flow_dir, tracked, pbm, conditions,
                                                   top_fractions)
            written.append(label_brhr_csv(
                os.path.join(run_dir, f"label_brhr_{name}.csv"), ptable))
    return written


def _finished_runs(runs_root):
    """Every method run directory under `runs_root` whose flow/ holds at least one checkpoint."""
    out = []
    for dirpath, dirnames, _ in os.walk(runs_root):
        if os.path.basename(dirpath) == "flow" and os.path.exists(
                os.path.join(dirpath, "index.json")):
            out.append(os.path.dirname(dirpath))
    return sorted(out)


if __name__ == "__main__":
    import argparse

    from ..utils.config import load_config

    ap = argparse.ArgumentParser(description="Roll condition-BRHR over finished runs.")
    ap.add_argument("run", nargs="?", help="a single run dir; omit to sweep all finished runs")
    ap.add_argument("--no-predicted", action="store_true", help="skip predicted releases")
    ap.add_argument("--skip", action="append", default=[],
                    help="skip run dirs containing this substring (repeatable); use it to "
                         "leave a still-training run alone, then re-run to fill it in")
    args = ap.parse_args()

    cfg = load_config()
    from .tcrxai import load_benchmark  # noqa: F401  (ensure toolkit on path early)
    from ..data.tracked import load_tracked_set
    tracked = load_tracked_set("tcrxai", cfg)

    runs = [args.run] if args.run else _finished_runs(cfg.path("runs"))
    if args.skip:
        runs = [r for r in runs if not any(s in r for s in args.skip)]
    print(f"[label-brhr] {len(runs)} run(s)", flush=True)
    for r in runs:
        try:
            files = analyze_run(r, cfg, tracked=tracked, predicted=not args.no_predicted)
            print(f"  {r}: wrote {len(files)} file(s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {r}: FAILED {exc!r}", flush=True)
