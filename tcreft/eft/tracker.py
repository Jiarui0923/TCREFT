"""In-place multi-method attribution tracking."""
from __future__ import annotations

import os
import sys

import numpy as np

from ..eval import brhr as brhr_eval
from ..eval import tcrxai as tcrxai_mod
from .flow import TOTAL_SLOTS, TrackWriter, pack_regions


class MultiMethodTracker:
    def __init__(self, adaptor, layout, tracked_df, methods, cfg, device="cpu",
                 extra_attrs=None, brhr=None, top_fractions=None, track_set="tcrxai"):
        self.adaptor = adaptor
        self.layout = layout
        self.track_df = tracked_df.reset_index(drop=True)
        self.methods = list(methods)
        self.cfg = cfg
        self.device = device
        self.track_set = track_set
        self.extra_attrs = extra_attrs or {}
        self.top_fractions = top_fractions
        self.ids = self.track_df["track_id"].to_numpy(np.int64)
        self.groups = self.track_df["group_id"].to_numpy(np.int64)
        self.n = len(self.track_df)

        self.brhr = (track_set == "tcrxai") if brhr is None else bool(brhr)
        self._bm = None
        if self.brhr and track_set != "tcrxai":
            raise ValueError("BRHR requires track_set='tcrxai' (structural ground truth)")
        if self.brhr:
            self._tcrxai_dir = cfg.path("tcrxai")
            brhr_eval.set_benchmark_dir(self._tcrxai_dir)

        self.writers = {}
        for m in self.methods:
            self.writers[m] = TrackWriter(
                self.layout.flow_dir(m), method=m, track_set=track_set,
                extra_attrs=self.extra_attrs)
        self.n_written = 0

    def _benchmark(self):
        if self._bm is None:
            self._bm = tcrxai_mod.load_benchmark(self._tcrxai_dir)
        return self._bm

    def _pack(self, per_sample):
        att = np.full((self.n, TOTAL_SLOTS), np.nan, dtype=np.float32)
        raw = np.full((self.n, TOTAL_SLOTS), np.nan, dtype=np.float32)
        for i in range(self.n):
            entries = per_sample.get(i)
            if not entries:
                continue  # model could not score this row
            pack_regions(entries, out=att[i])
            pack_regions([{**e, "attention_weights": e.get("attention_weights_raw", [])}
                          for e in entries], out=raw[i])
        return att, raw

    def _score_brhr(self, method, att, key, accuracy=None):
        bm = self._benchmark()
        tab = brhr_eval.evaluate(att, bm, key=key, method=method,
                                 top_fractions=self.top_fractions)
        brhr_eval.append_csv(self.layout.brhr_csv(method), tab)
        labels = {g: g for g in bm.groups()} if "group_label" in self.track_df else None
        gtab = brhr_eval.evaluate_groups(att, bm, key=key, method=method,
                                         top_fractions=self.top_fractions,
                                         group_labels=labels, accuracy=accuracy)
        brhr_eval.append_csv(self.layout.brhr_groups_csv(method), gtab)
        return tab

    def step(self, model, key, accuracy=None, score=None, label=None):
        """Record one checkpoint across all methods. Never raises into training."""
        for method in self.methods:
            try:
                per_sample = self.adaptor.attribute(model, method, self.track_df,
                                                    device=self.device)
            except Exception as e:  # noqa: BLE001
                print(f"  [track] {method} attribution failed at {key}: {e!r}",
                      file=sys.stderr, flush=True)
                continue
            att, raw = self._pack(per_sample)
            self.writers[method].write(key=key, ids=self.ids, attribution=att,
                                       attribution_raw=raw, score=score, label=label,
                                       group_id=self.groups)
            # Adaptor-specific extra recording (for example TCR-SRIM contact maps).
            recorder = getattr(self.adaptor, "record_extra", None)
            if callable(recorder):
                try:
                    recorder(model, method, self.track_df, key,
                             self.layout.contactmaps_dir(method), device=self.device)
                except Exception as e:  # noqa: BLE001
                    print(f"  [track] {method} extra-record failed at {key}: {e!r}",
                          file=sys.stderr, flush=True)
            if self.brhr:
                try:
                    tab = self._score_brhr(method, att, key, accuracy=accuracy)
                    pep = tab[(tab.region == "peptide") & (tab.contact == "nearest")]
                    pep = pep[np.isclose(pep.top_fraction, 0.25)]
                    if len(pep):
                        r = pep.iloc[0]
                        print(f"  [brhr] {key} {method} peptide nBRHR.25={r.brhr:.4f} "
                              f"roc_auc={r.roc_auc:.4f}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  [brhr] {method} failed at {key}: {e!r}",
                          file=sys.stderr, flush=True)
        self.n_written += 1

    def close(self):
        for w in self.writers.values():
            w.close()
