"""Reader for a TCR-XAI benchmark release."""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

# Ground-truth region names, and the partner regions each is measured against.
# The peptide is scored against the two CDR3 loops together, which is the
# definition QCAI's TCRpMHCSurfaceBenchmark uses.
PARTNERS = {
    "peptide": ["CDR3a", "CDR3b"],
    "CDR1a": ["peptide"], "CDR2a": ["peptide"], "CDR3a": ["peptide"],
    "CDR1b": ["peptide"], "CDR2b": ["peptide"], "CDR3b": ["peptide"],
    "MHC_A": ["peptide"], "MHC_B": ["peptide"],
    "MHC_G_ALPHA1": ["peptide"], "MHC_G_ALPHA2": ["peptide"],
}

# QCAI names for the same three vectors.
ALIASES = {"epitope": "peptide", "alpha": "CDR3a", "beta": "CDR3b"}

METRICS = ("nearest", "ca")


class TCRXAIBenchmark:
    """A frozen benchmark release: contact maps plus their sample table.

    The release is two files - contact_maps.npz and samples.csv - and this
    class is the only thing needed to read them:

        bm = TCRXAIBenchmark("benchmark/20260825")
        bm.dataframe                                  # pandas view
        bm.contact_map("TCRX0001_1ao7", "CDR3a", "peptide")
        bm.ground_truth("peptide")                    # per-sample distances

    The archive is opened lazily and arrays are cached once read, so scoring a
    single region never touches the rest of the release.
    """

    def __init__(self, path, samples=None):
        self.path = str(path)
        self.samples_csv = os.path.join(self.path, "samples.csv")
        self.npz_path = os.path.join(self.path, "contact_maps.npz")
        if not os.path.exists(self.samples_csv):
            raise FileNotFoundError(
                "samples.csv not found in {}".format(self.path))
        if not os.path.exists(self.npz_path):
            raise FileNotFoundError(
                "contact_maps.npz not found in {}".format(self.path))

        frame = pd.read_csv(self.samples_csv, dtype={"resolution": "float64"},
                            keep_default_na=False, na_values=[""])
        if samples is not None:
            keep = set(samples)
            frame = frame[frame["folder_name"].isin(keep)].reset_index(drop=True)
        self._frame = frame
        self._archive = None
        self._cache = {}

    # -- basics -----------------------------------------------------------

    def __len__(self):
        return len(self._frame)

    def __repr__(self):
        return "TCRXAIBenchmark({!r}, {} samples)".format(self.path, len(self))

    def __getitem__(self, key):
        """Row by position, by sample_id, or by folder_name."""
        if isinstance(key, (int, np.integer)):
            return self._frame.iloc[int(key)]
        match = self._frame[(self._frame["folder_name"] == key)
                            | (self._frame["sample_id"] == key)]
        if match.empty:
            raise KeyError(key)
        return match.iloc[0]

    def __iter__(self):
        for _, row in self._frame.iterrows():
            yield row

    @property
    def dataframe(self):
        """The sample table, including sequences, metadata and index keys."""
        return self._frame

    @property
    def sample_ids(self):
        return list(self._frame["sample_id"])

    @property
    def folder_names(self):
        return list(self._frame["folder_name"])

    # -- arrays -----------------------------------------------------------

    @property
    def archive(self):
        if self._archive is None:
            self._archive = np.load(self.npz_path, allow_pickle=False)
        return self._archive

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None

    def _prefix(self, sample):
        if isinstance(sample, (int, np.integer)):
            return self._frame.iloc[int(sample)]["map_key_prefix"]
        row = self[sample]
        return row["map_key_prefix"]

    def pair_key(self, sample, region_a, region_b, metric="nearest"):
        """The npz key holding one map."""
        if metric not in METRICS:
            raise ValueError("metric must be one of {}".format(METRICS))
        return "{}__{}__{}__{}".format(
            self._prefix(sample), region_a, region_b, metric)

    def has_map(self, sample, region_a, region_b, metric="nearest"):
        return self.pair_key(sample, region_a, region_b, metric) in self.archive

    def contact_map(self, sample, region_a, region_b, metric="nearest"):
        """One contact map as a 2-D array of distances in angstrom.

        Rows are the residues of ``region_a`` and columns those of
        ``region_b``. NaN marks a distance that could not be measured.
        """
        key = self.pair_key(sample, region_a, region_b, metric)
        if key not in self._cache:
            if key not in self.archive:
                raise KeyError(
                    "no {} map for {} in this release".format(
                        "{} x {}".format(region_a, region_b), self._prefix(sample)))
            self._cache[key] = np.asarray(self.archive[key], dtype=float)
        return self._cache[key]

    def residue_labels(self, sample, region_a, region_b, axis="rows"):
        """Author residue labels along one axis of a map, as 'chain:resid'."""
        key = "{}__{}__{}__{}".format(
            self._prefix(sample), region_a, region_b,
            "rows" if axis in ("rows", 0) else "cols")
        if key not in self.archive:
            raise KeyError(key)
        return [str(v) for v in self.archive[key]]

    # -- ground truth -----------------------------------------------------

    def _region_vector(self, sample, region, metric):
        """Minimum distance from each residue of ``region`` to its partner."""
        region = ALIASES.get(region, region)
        partners = PARTNERS.get(region)
        if partners is None:
            raise ValueError("unknown region {!r}; known: {}".format(
                region, sorted(set(PARTNERS) | set(ALIASES))))

        stacked = []
        for partner in partners:
            # maps are stored one way round only, so try both orientations and
            # reduce along whichever axis belongs to the partner
            if self.has_map(sample, region, partner, metric):
                matrix = self.contact_map(sample, region, partner, metric)
                stacked.append(np.nanmin(matrix, axis=1))
            elif self.has_map(sample, partner, region, metric):
                matrix = self.contact_map(sample, partner, region, metric)
                stacked.append(np.nanmin(matrix, axis=0))
        if not stacked:
            return None
        widths = {len(v) for v in stacked}
        if len(widths) != 1:
            return None
        return np.nanmin(np.stack(stacked), axis=0)

    def ground_truth(self, region="peptide", metric="nearest", fill=np.nan):
        """Per-residue ground-truth distances, one 1-D array per sample.

        The value at each position is the minimum distance in angstrom from
        that residue to its binding partner, so **smaller means more
        important**. Samples whose region is missing yield an empty array.

        ``region`` accepts the QCAI names too: ``epitope``, ``alpha``, ``beta``.
        """
        out = []
        for name in self.folder_names:
            with np.errstate(invalid="ignore"):
                vector = self._region_vector(name, region, metric)
            out.append(np.asarray([]) if vector is None
                       else np.nan_to_num(vector, nan=fill) if np.isfinite(fill)
                       else vector)
        return out

    # -- subsets ----------------------------------------------------------

    def filter(self, **conditions):
        """A new benchmark over the rows matching every condition.

            bm.filter(group_id="G002")
            bm.filter(mhc_type="class_I", tcell_species="Homo sapiens")
        """
        frame = self._frame
        for column, value in conditions.items():
            if column not in frame.columns:
                raise KeyError("no column {!r} in samples.csv".format(column))
            if isinstance(value, (list, tuple, set)):
                frame = frame[frame[column].isin(list(value))]
            else:
                frame = frame[frame[column] == value]
        subset = TCRXAIBenchmark(self.path, samples=list(frame["folder_name"]))
        subset._cache = self._cache          # share what has already been read
        subset._archive = self._archive
        return subset

    def groups(self):
        """{group_id: [row positions]} for every group in this release."""
        out = {}
        for position, value in enumerate(self._frame["group_id"]):
            out.setdefault(value, []).append(position)
        return out

    def group_table(self):
        """One row per group: size, and the peptides it spans."""
        frame = self._frame
        records = []
        for group_id, positions in sorted(self.groups().items()):
            rows = frame.iloc[positions]
            peptides = sorted(set(rows["peptide_seq"].dropna()))
            records.append({
                "group_id": group_id,
                "n_samples": len(positions),
                "n_distinct_peptides": len(peptides),
                "representative_peptide": peptides[0] if peptides else "",
                "mhc_types": " ".join(sorted(set(rows["mhc_type"].dropna()))),
            })
        return pd.DataFrame.from_records(records)
