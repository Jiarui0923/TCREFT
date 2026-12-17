"""The model portal: one adaptor per model, a single uniform interface."""
from __future__ import annotations

import abc


class ModelAdaptor(abc.ABC):
    """Uniform portal to one binding predictor."""

    #: short model name used in run paths and flow method prefixes.
    name: str = ""
    #: interpretability method names this model supports (see tcreft.eft.flow.METHOD_REGIONS).
    supported_methods: list = []

    def __init__(self, cfg, **kwargs):
        self.cfg = cfg
        self.options = kwargs

    # ------------------------------------------------------------------ lifecycle
    @abc.abstractmethod
    def build(self, seed=0, **kwargs):
        """Construct and return a fresh model instance (seeded)."""

    @abc.abstractmethod
    def train(self, train_ds, val_ds=None, seed=0, epochs=None, track_every=1,
              tracker=None, **kwargs):
        """Run one training, invoking `tracker.step(...)` at each tracked checkpoint."""

    # ------------------------------------------------------------------ inference
    @abc.abstractmethod
    def predict(self, model, df, device="cpu", **kwargs):
        """Return a per-row binder score aligned with `df` (higher means more likely)."""

    @abc.abstractmethod
    def encode(self, df):
        """Turn a common-schema frame into this model's own input frame."""

    # ------------------------------------------------------------------ explanation
    @abc.abstractmethod
    def attribute(self, model, method, df, device="cpu", **kwargs) -> dict:
        """Per-residue attribution for `method` over `df`."""

    def features(self, model, df, region, device="cpu", **kwargs):
        """Per-residue feature vectors for the given region, for clustering (Step 5)."""
        raise NotImplementedError(f"{self.name} exposes no residue features")

    # ------------------------------------------------------------------ layout
    def region_layout(self):
        """Regions this model consumes, from the flow method table (first method)."""
        from ..eft.flow import METHOD_REGIONS
        regions = set()
        for m in self.supported_methods:
            regions.update(METHOD_REGIONS.get(m, []))
        return sorted(regions)
