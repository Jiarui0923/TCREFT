"""Dataset registry."""
from __future__ import annotations

_REGISTRY = {
    "immrep23": ("tcreft.data.immrep23", "IMMREP23"),
    "immrep25": ("tcreft.data.immrep25", "IMMREP25"),
    "assessment": ("tcreft.data.assessment", "Assessment"),
    "native": ("tcreft.data.native", "Native"),
}


def get_dataset(name, cfg, **kwargs):
    import importlib
    if name not in _REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(_REGISTRY)}")
    module, cls = _REGISTRY[name]
    return getattr(importlib.import_module(module), cls)(cfg, **kwargs)


def dataset_names():
    return sorted(_REGISTRY)
