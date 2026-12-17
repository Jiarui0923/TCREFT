"""Model-adaptor registry."""
from __future__ import annotations

_REGISTRY = {
    "mixtcrpred": ("tcreft.adaptors.mixtcrpred", "MixTCRpredAdaptor"),
    "nettcr2.2": ("tcreft.adaptors.nettcr", "NetTCRAdaptor"),
    "tcr-srim": ("tcreft.adaptors.tcrsrim", "TCRSRIMAdaptor"),
    "tulip": ("tcreft.adaptors.tulip", "TulipAdaptor"),
}


def get_adaptor(name, cfg, **kwargs):
    import importlib
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(_REGISTRY)}")
    module, cls = _REGISTRY[name]
    return getattr(importlib.import_module(module), cls)(cfg, **kwargs)


def adaptor_names():
    return sorted(_REGISTRY)
