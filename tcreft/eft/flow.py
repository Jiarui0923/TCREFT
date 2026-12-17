"""The flow log format and canonical region layout for Explain from Training."""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

# (name, width) sized to the longest sequence in the data (not a model's padding), so a residue
# a model cannot see stays NaN rather than dropping off a short slot.
CANONICAL_REGIONS = [
    ("peptide", 20),
    ("CDR1a", 12),
    ("CDR2a", 12),
    ("CDR3a", 25),
    ("CDR1b", 12),
    ("CDR2b", 12),
    ("CDR3b", 25),
    ("MHC", 1),
]
TOTAL_SLOTS = sum(w for _, w in CANONICAL_REGIONS)  # 119

REGION_SLICES = {}
_off = 0
for _name, _w in CANONICAL_REGIONS:
    REGION_SLICES[_name] = (_off, _off + _w)
    _off += _w

ALPHA_REGIONS = ["CDR1a", "CDR2a", "CDR3a"]
BETA_REGIONS = ["CDR1b", "CDR2b", "CDR3b"]
SHARED_REGIONS = ["peptide", "CDR3a", "CDR3b"]  # consumed by every model

# Which regions each method consumes; everything else stays NaN.
METHOD_REGIONS = {
    "nettcr2.2_gradcam": ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"],
    "mixtcrpred_attnlrp": ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"],
    "mixtcrpred_gradcam": ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"],
    "tulip_qcai_mhc": ["peptide", "CDR3a", "CDR3b", "MHC"],
    "tulip_qcai_nomhc": ["peptide", "CDR3a", "CDR3b"],
    "tulip_attnlrp_mhc": ["peptide", "CDR3a", "CDR3b", "MHC"],
    "tcrsrim_contactmap": ["peptide", "CDR3a", "CDR3b"],
}

# CDR3 convention per method, recorded in the HDF5 so residue positions are never silently
# misaligned between models (trimmed = no leading C / trailing F; extended = anchored IMGT).
CDR3_CONVENTION = {
    "nettcr2.2_gradcam": "trimmed",
    "mixtcrpred_attnlrp": "extended",
    "mixtcrpred_gradcam": "extended",
    "tulip_qcai_mhc": "extended",
    "tulip_qcai_nomhc": "extended",
    "tulip_attnlrp_mhc": "extended",
    "tcrsrim_contactmap": "extended",
}


def pack_regions(entries, out=None):
    """Pack attribution entries into the canonical 119-slot vector."""
    vec = np.full(TOTAL_SLOTS, np.nan, dtype=np.float32) if out is None else out
    for e in entries:
        name = e["input_name"]
        if name not in REGION_SLICES:
            continue
        s, t = REGION_SLICES[name]
        w = np.asarray(e.get("attention_weights", []), dtype=np.float32)
        n = min(len(w), t - s)
        if n:
            vec[s:s + n] = w[:n]
    return vec


def region_mass(mat, regions):
    """Summed attribution over `regions` for each row of `mat` shaped [N, 119]."""
    total = np.zeros(len(mat), dtype=np.float64)
    for r in regions:
        s, t = REGION_SLICES[r]
        total += np.nansum(mat[:, s:t], axis=1)
    return total


class TrackWriter:
    """Append per-checkpoint attributions in lfm's FlowCollector layout."""

    INDEX_FILE = "index.json"

    def __init__(self, path, method, track_set="", extra_attrs=None):
        self.path = path
        self.method = method
        self.track_set = track_set
        self.extra_attrs = extra_attrs or {}
        os.makedirs(self.path, exist_ok=True)
        self.index_path = os.path.join(self.path, self.INDEX_FILE)
        self.index = []
        if os.path.exists(self.index_path):
            with open(self.index_path) as fh:
                self.index = json.load(fh)

    def _write_index(self):
        with open(self.index_path, "w") as fh:
            json.dump(self.index, fh, indent=2)

    def write(self, key, ids, attribution, attribution_raw=None,
              score=None, label=None, group_id=None):
        """Write one checkpoint. `key` labels it (for example `epoch_0007`)."""
        import h5py

        ids = np.asarray(ids, dtype=np.int64)
        attribution = np.asarray(attribution, dtype=np.float32)
        if attribution.ndim != 2 or attribution.shape[1] != TOTAL_SLOTS:
            raise ValueError(
                f"attribution must be [N, {TOTAL_SLOTS}], got {attribution.shape}")

        ts = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        filename = f"{ts}.h5"
        with h5py.File(os.path.join(self.path, filename), "w") as f:
            f.create_dataset("ordered_ids", data=ids)
            f.create_dataset("attribution", data=attribution)
            if attribution_raw is not None:
                f.create_dataset("attribution_raw",
                                 data=np.asarray(attribution_raw, dtype=np.float32))
            if score is not None:
                f.create_dataset("score", data=np.asarray(score, dtype=np.float32))
            if label is not None:
                f.create_dataset("label", data=np.asarray(label, dtype=np.int8))
            if group_id is not None:
                f.create_dataset("group_id", data=np.asarray(group_id, dtype=np.int64))
            f.attrs["method"] = self.method
            f.attrs["track_set"] = self.track_set
            f.attrs["key"] = str(key)
            f.attrs["regions"] = json.dumps(CANONICAL_REGIONS)
            f.attrs["cdr3_convention"] = CDR3_CONVENTION.get(self.method, "unknown")
            f.attrs["consumed_regions"] = json.dumps(METHOD_REGIONS.get(self.method, []))
            for k, v in self.extra_attrs.items():
                f.attrs[k] = v

        self.index.append({"id": len(self.index), "filename": filename, "key": str(key)})
        self._write_index()

    def close(self):
        self._write_index()


def read_flow(path):
    """Read a flow directory back as `(keys, stacks, ids_ref, attrs)`."""
    import h5py

    with open(os.path.join(path, "index.json")) as fh:
        index = json.load(fh)
    keys, stacks, ids_ref, attrs = [], {}, None, {}
    for rec in index:
        with h5py.File(os.path.join(path, rec["filename"]), "r") as f:
            ids = f["ordered_ids"][:]
            if ids_ref is None:
                ids_ref = ids
                attrs = dict(f.attrs)
            elif not np.array_equal(ids, ids_ref):
                raise ValueError(
                    f"tracked subset changed at checkpoint {rec['key']!r}; "
                    "drift is only meaningful over a fixed subset")
            for name in f.keys():
                if name == "ordered_ids":
                    continue
                stacks.setdefault(name, []).append(f[name][:])
        keys.append(rec["key"])
    out = {k: np.stack(v, axis=-1) for k, v in stacks.items()}  # [..., T]
    return keys, out, ids_ref, attrs
