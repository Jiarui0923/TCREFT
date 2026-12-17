"""Command-line entry point."""
from __future__ import annotations

import argparse
import os

import yaml

from .adaptors import get_adaptor
from .data.tracked import load_tracked_set
from .eft.tracker import MultiMethodTracker
from .eft.trajectory import analyse
from .log.run import RunLayout
from .utils.config import load_config

# train-block keys that name data files and should be resolved against the repo root.
_PATH_KEYS = ["train_csv", "val_csv", "test_csv", "train_dir", "test_dir",
              "train_data", "test_data"]


def _resolve_train_paths(cfg, train_kw):
    out = dict(train_kw)
    for k in _PATH_KEYS:
        if k in out and isinstance(out[k], str):
            out[k] = cfg.resolve(out[k])
    return out


def cmd_train(cfg, exp):
    model_name = exp["model"]["name"]
    scope = exp.get("scope", "pan")
    seed = int(exp.get("seed", 0))
    device = exp.get("device", cfg.get("device", "cpu"))
    interps = exp["interps"]
    brhr_cfg = exp.get("brhr", {}) or {}

    adaptor = get_adaptor(model_name, cfg, **exp["model"].get("kwargs", {}))
    layout = RunLayout(cfg.path("runs"), model_name, scope, seed)
    tracked = load_tracked_set(exp.get("tracked_set", "tcrxai"), cfg)
    tracker = MultiMethodTracker(
        adaptor, layout, tracked, interps, cfg, device=device,
        top_fractions=brhr_cfg.get("top_fractions"),
        track_set=exp.get("tracked_set", "tcrxai"),
        extra_attrs={"seed": str(seed), "scope": scope, "model": model_name})

    train_kw = _resolve_train_paths(cfg, exp.get("train", {}))
    # A `data:` block loads a dataset module (optionally allele-filtered) and prepares the
    # model's own train/test CSVs, overriding any direct paths in the train block.
    if "data" in exp:
        train_kw.update(_prepare_data(cfg, model_name, adaptor, exp["data"],
                                      layout.shared_dir()))
    print(f"[train] {model_name} scope={scope} seed={seed} interps={interps}", flush=True)
    adaptor.train(tracker=tracker, seed=seed, layout=layout, **train_kw)

    layout.write_manifest(interps, extra={"experiment": exp})
    with open(layout.config_path(), "w") as fh:
        yaml.safe_dump(exp, fh, sort_keys=False)

    # Offline trajectory analysis per method.
    for m in interps:
        try:
            analyse(layout.flow_dir(m), layout.trajectory_dir(m),
                    perf_path=layout.performance_csv(), brhr_path=layout.brhr_csv(m))
        except Exception as e:  # noqa: BLE001
            print(f"[analyze] {m} failed: {e!r}", flush=True)
    print(f"[done] outputs under {os.path.dirname(layout.shared_dir())}", flush=True)


def _prepare_data(cfg, model_name, adaptor, data_spec, out_dir):
    """Load a dataset module (optionally allele-filtered), write the model's train/test CSVs."""
    import os

    from .data import get_dataset

    module = data_spec["module"]
    kw = {}
    if module == "native":
        kw["model"] = model_name
    dm = get_dataset(module, cfg, allele=data_spec.get("allele"), **kw)
    train_df, test_df = dm.train(), dm.test()
    allele = data_spec.get("allele")
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"dataset '{module}' for model '{model_name}'"
            + (f" filtered to allele {allele}" if allele else "")
            + f" has no rows (train={len(train_df)}, test={len(test_df)}). "
            "This model's training corpus does not cover that allele; choose a "
            "different allele or a corpus that carries it.")
    ddir = os.path.join(out_dir, "data")
    os.makedirs(ddir, exist_ok=True)
    tr, te = os.path.join(ddir, "train.csv"), os.path.join(ddir, "test.csv")

    if model_name == "mixtcrpred":
        adaptor._mix_frame(train_df).to_csv(tr, index=False)
        adaptor._mix_frame(test_df).to_csv(te, index=False)
        return {"train_csv": tr, "test_csv": te}
    if model_name == "nettcr2.2":
        adaptor._nettcr_frame(train_df).to_csv(tr, index=False)
        adaptor._nettcr_frame(test_df).to_csv(te, index=False)
        return {"train_csv": tr, "val_csv": te, "test_csv": te}
    if model_name == "tulip":
        adaptor._tulip_frame(train_df).to_csv(tr, index=False)
        adaptor._tulip_frame(test_df).to_csv(te, index=False)
        return {"train_dir": tr, "test_dir": te}
    if model_name == "tcr-srim":
        adaptor._write_data_csv(train_df, tr)
        adaptor._write_data_csv(test_df, te)
        return {"train_csv": tr, "test_csv": te}
    raise ValueError(f"no data preparation for model {model_name!r}")


def cmd_analyze(cfg, args):
    """Run trajectory analysis on one method run directory (containing flow/)."""
    run = os.path.abspath(args.run)
    flow = os.path.join(run, "flow")
    brhr = os.path.join(run, "brhr.csv")
    # The shared performance.csv lives under the matching _shared/{seed}/{datetime}.
    parts = run.rstrip("/").split(os.sep)
    perf = None
    if len(parts) >= 5:
        model, scope, method, seed, dt = parts[-5:]
        perf = os.path.join(os.sep.join(parts[:-5]), model, scope, "_shared", seed, dt,
                            "performance.csv")
    out = args.out or os.path.join(run, "trajectory")
    res = analyse(flow, out, perf_path=perf, brhr_path=brhr,
                  top_fraction=args.top_fraction)
    print(res["summary"])
    print(f"\n-> {out}")


def _story_versions(cfg, version):
    """Resolve a version spec to [(name, benchmark_dir, out_subdir)]."""
    import os as _os
    if version == "all":
        proot = cfg.path("tcrxai_predicted")
        preds = sorted(n for n in _os.listdir(proot)
                       if _os.path.isdir(_os.path.join(proot, n))
                       and _os.path.exists(_os.path.join(proot, n, "contact_maps.npz")))
        names = ["real"] + preds
    else:
        names = [version]
    out = []
    for nm in names:
        if nm == "real":
            out.append((nm, cfg.path("tcrxai_labeled"), "pcluster"))
        else:
            out.append((nm, _os.path.join(cfg.path("tcrxai_predicted"), nm),
                        f"pcluster_{nm}"))
    return out


def cmd_story(cfg, args):
    """Build the model-level story artifacts for one run or every finished run."""
    from .data.tracked import load_tracked_set
    from .eft.case_study import build_case_studies
    from .eft.cluster import pcluster_residues
    from .eft.model_story import build_level1_model, write_cluster_thumbs
    from .eft.paper_figs import build_paper_figs
    from .eft.sep_tree import build_sep_tree
    from .eft.struct_labels import StructLabelLabeler
    from .eval import tcrxai
    from .eval.label_brhr import _finished_runs
    from .plot.tree_fig import build_tree_figures

    parts = ({"pcluster", "tree", "paper", "cases"} if args.parts == "all"
             else set(args.parts.split(",")))
    tracked = load_tracked_set("tcrxai", cfg)
    versions = _story_versions(cfg, args.version)
    benchmarks = {nm: tcrxai.load_benchmark(d) for nm, d, _sub in versions}
    primary = "real" if args.version == "all" else args.version
    primary_bm = benchmarks.get(primary) or next(iter(benchmarks.values()))
    runs = _finished_runs(cfg.path("runs")) if args.all_runs else [os.path.abspath(args.run)]
    print(f"[story] {len(runs)} run(s); parts={sorted(parts)}; versions={list(benchmarks)}",
          flush=True)
    for run in runs:
        try:
            res = pcluster_residues(os.path.join(run, "flow"), top_examples=args.top_examples)
        except Exception as exc:  # noqa: BLE001
            print(f"  {run}: FAILED clustering {exc!r}", flush=True)
            continue
        if res["k"] == 0:
            print(f"  {run}: no attended residues", flush=True)
            continue
        L1 = os.path.join(run, "story", "level1_model")
        # TCR-SRIM clusters live on the CDR3 loops, where the default drops `contact MHC`/`buries
        # MHC`; keep every MHC label for TCR-SRIM so its interface roles are not suppressed.
        model = os.path.normpath(run).split(os.sep)[-5]
        excl = () if model == "tcr-srim" else ("contact MHC", "buries MHC")
        if "pcluster" in parts:
            for nm, _d, sub in versions:
                try:
                    build_level1_model(run, cfg, benchmarks[nm],
                                       out_dir=os.path.join(L1, sub),
                                       label_mode=args.label_mode,
                                       top_examples=args.top_examples, tracked=tracked, res=res,
                                       exclude=excl, exclude_keep_regions=("peptide",))
                except Exception as exc:  # noqa: BLE001
                    print(f"  {run} pcluster[{nm}]: FAILED {exc!r}", flush=True)
        # tree / paper / cases: primary version only, canonical paths
        if parts & {"tree", "paper", "cases"}:
            thumbs = os.path.join(L1, "logs", "cluster_thumbs")
            labeler = StructLabelLabeler(primary_bm, tracked)
            try:
                write_cluster_thumbs(res, tracked, thumbs)
                tree = build_sep_tree(run, cfg, primary_bm, tracked, res, L1, labeler=labeler)
            except Exception as exc:  # noqa: BLE001
                print(f"  {run} tree: FAILED {exc!r}", flush=True); tree = None
            if tree is not None:
                model = os.path.normpath(run).split(os.sep)[-5] if len(
                    os.path.normpath(run).split(os.sep)) >= 5 else "model"
                if "tree" in parts:
                    try:
                        build_tree_figures(tree, thumbs, L1, title=model)
                    except Exception as exc:  # noqa: BLE001
                        print(f"  {run} tree_fig: FAILED {exc!r}", flush=True)
                if "paper" in parts:
                    try:
                        build_paper_figs(tree, thumbs, os.path.join(L1, "paper_figs"))
                    except Exception as exc:  # noqa: BLE001
                        print(f"  {run} paper: FAILED {exc!r}", flush=True)
            if "cases" in parts:
                try:
                    build_case_studies(run, cfg, primary_bm, tracked, res)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {run} cases: FAILED {exc!r}", flush=True)
        print(f"  {run}: done", flush=True)


def cmd_eval(cfg, exp):
    from .eval import run_eval
    run_eval.run(cfg, exp)


def cmd_plot(cfg, exp):
    from .plot import run_plot
    run_plot.run(cfg, exp)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tcreft")
    sub = ap.add_subparsers(dest="command", required=True)

    for name in ["train", "eval", "plot"]:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="experiment YAML")
        p.add_argument("--base", default=None, help="base config.yaml (optional)")

    pa = sub.add_parser("analyze")
    pa.add_argument("--run", required=True, help="a method run dir containing flow/")
    pa.add_argument("--out", default=None)
    pa.add_argument("--top_fraction", type=float, default=0.25)
    pa.add_argument("--base", default=None)

    ps = sub.add_parser("story")
    ps.add_argument("--run", default=None, help="a method run dir containing flow/")
    ps.add_argument("--all-runs", action="store_true", help="sweep every finished run")
    ps.add_argument("--version", default="real",
                    help="real | boltz2 | alphafold3 | openfold3 | tfold_tcr | all")
    ps.add_argument("--label-mode", default="auto",
                    help="auto | dominant | top | fragment")
    ps.add_argument("--parts", default="all",
                    help="all, or a comma list of: pcluster,tree,paper,cases")
    ps.add_argument("--top-examples", type=int, default=5)
    ps.add_argument("--base", default=None)

    args = ap.parse_args(argv)

    if args.command == "analyze":
        cfg = load_config(base=args.base) if args.base else load_config()
        return cmd_analyze(cfg, args)

    if args.command == "story":
        if not args.run and not args.all_runs:
            ap.error("story needs --run <dir> or --all-runs")
        cfg = load_config(base=args.base) if args.base else load_config()
        return cmd_story(cfg, args)

    # Layer the experiment YAML on the base config so a `paths:` block in the experiment
    # overrides repo defaults; the raw experiment dict carries model/interps/train.
    base = args.base or None
    cfg = (load_config(experiment=args.config, base=base) if base
           else load_config(experiment=args.config))
    exp = _load_exp(args.config)
    if args.command == "train":
        return cmd_train(cfg, exp)
    if args.command == "eval":
        return cmd_eval(cfg, exp)
    if args.command == "plot":
        return cmd_plot(cfg, exp)


def _load_exp(path):
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


if __name__ == "__main__":
    main()
