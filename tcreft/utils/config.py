"""Configuration loading and path resolution."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

# The repo root is the parent of the tcreft package directory.
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PACKAGE_DIR)
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "config.yaml")


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursively merge `over` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config:
    """A resolved configuration."""

    def __init__(self, data: dict):
        self.data = data
        self.root = os.path.abspath(data.get("root", REPO_ROOT))

    def resolve(self, p: str) -> str:
        """Return `p` as an absolute path, joining against `root` when relative."""
        if os.path.isabs(p):
            return p
        return os.path.normpath(os.path.join(self.root, p))

    def path(self, *keys: str) -> str:
        """Resolve a path stored under the nested `paths:` block."""
        node: Any = self.data.get("paths", {})
        for key in keys:
            node = node[key]
        if not isinstance(node, str):
            raise TypeError(f"paths.{'.'.join(keys)} is not a string: {node!r}")
        return self.resolve(node)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data


def load_yaml(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(experiment: str | dict | None = None,
                base: str = DEFAULT_CONFIG) -> Config:
    """Load the base `config.yaml`, optionally layered with an experiment config."""
    data = load_yaml(base)
    if experiment is not None:
        over = experiment if isinstance(experiment, dict) else load_yaml(experiment)
        data = _deep_merge(data, over)
    return Config(data)
