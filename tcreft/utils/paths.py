"""Put external model source trees on `sys.path` in one place."""
from __future__ import annotations

import os
import sys

from .config import Config

# Sub-directories to add for each model, relative to its source root. Empty string means
# the model root itself. These mirror how each upstream repo lays out its importable code.
_MODEL_SRC_SUBDIRS = {
    "mixtcrpred": ["", "src"],
    "nettcr2.2": ["", "src"],
    "tulip": ["", "src"],
    "qcai": [""],
    "tcr-srim": [""],
    "interplm": ["", "interplm"],
}


def register_model_paths(cfg: Config, models: list[str] | None = None) -> list[str]:
    """Add the requested models' source dirs to `sys.path`; return what was added."""
    declared = cfg.data.get("paths", {}).get("models", {})
    names = models if models is not None else list(declared)
    added: list[str] = []
    for name in names:
        if name not in declared:
            continue
        root = cfg.path("models", name)
        for sub in _MODEL_SRC_SUBDIRS.get(name, [""]):
            d = os.path.join(root, sub) if sub else root
            if os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
                added.append(d)
    return added
