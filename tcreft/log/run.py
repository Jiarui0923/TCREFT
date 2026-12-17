"""Run-directory layout for the scheme"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime


def sanitize(name: str) -> str:
    """Filesystem-safe token for an allele or scope name (for example `HLA-A*02`)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "unknown"


class RunLayout:
    """Resolve every path for one training run under the canonical scheme."""

    def __init__(self, runs_root, model, scope, seed, run_dt=None):
        self.runs_root = runs_root
        self.model = model
        self.scope = sanitize(scope)  # "pan" or an allele name
        self.seed = int(seed)
        self.dt = run_dt or datetime.now().strftime("%Y%m%d-%H%M%S")

    # -- per-method outputs ----------------------------------------------------
    def method_dir(self, method):
        d = os.path.join(self.runs_root, self.model, self.scope, method,
                         str(self.seed), self.dt)
        os.makedirs(d, exist_ok=True)
        return d

    def flow_dir(self, method):
        return os.path.join(self.method_dir(method), "flow")

    def brhr_csv(self, method):
        return os.path.join(self.method_dir(method), "brhr.csv")

    def brhr_groups_csv(self, method):
        return os.path.join(self.method_dir(method), "brhr_groups.csv")

    def trajectory_dir(self, method):
        return os.path.join(self.method_dir(method), "trajectory")

    def clusters_dir(self, method):
        return os.path.join(self.method_dir(method), "clusters")

    def contactmaps_dir(self, method):
        d = os.path.join(self.method_dir(method), "contactmaps")
        os.makedirs(d, exist_ok=True)
        return d

    # -- shared, method-independent artifacts ----------------------------------
    def shared_dir(self):
        d = os.path.join(self.runs_root, self.model, self.scope, "_shared",
                         str(self.seed), self.dt)
        os.makedirs(d, exist_ok=True)
        return d

    def checkpoints_dir(self):
        d = os.path.join(self.shared_dir(), "checkpoints")
        os.makedirs(d, exist_ok=True)
        return d

    def performance_csv(self):
        return os.path.join(self.shared_dir(), "performance.csv")

    def track_performance_csv(self):
        return os.path.join(self.shared_dir(), "track_performance.csv")

    def predictions_csv(self):
        return os.path.join(self.shared_dir(), "predictions.csv")

    def config_path(self):
        return os.path.join(self.shared_dir(), "config.yaml")

    def manifest_path(self):
        return os.path.join(self.shared_dir(), "manifest.json")

    def write_manifest(self, methods, extra=None):
        """Record the cross-links between the shared dir and the per-method dirs."""
        man = {
            "model": self.model, "scope": self.scope, "seed": self.seed,
            "datetime": self.dt, "methods": list(methods),
            "shared_dir": self.shared_dir(),
            "method_dirs": {m: self.method_dir(m) for m in methods},
        }
        if extra:
            man.update(extra)
        with open(self.manifest_path(), "w") as fh:
            json.dump(man, fh, indent=2, default=str)
        return man
