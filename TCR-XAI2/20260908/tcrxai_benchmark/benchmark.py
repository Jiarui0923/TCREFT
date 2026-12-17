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
    # class II names the groove sub-domains differently; both spellings are in
    # the archive, so both belong here (they were missing before 1.1.0)
    "MHC_ALPHA2": ["peptide"], "MHC_G_BETA1": ["peptide"],
}

# QCAI names for the same three vectors.
ALIASES = {"epitope": "peptide", "alpha": "CDR3a", "beta": "CDR3b"}

METRICS = ("nearest", "ca")

# The per-residue interface labels, added in release 20260908. A "contact"
# label names the residue's interface partner; an "angle" label names the
# residue's own region and marks the residues defining the complex's geometric
# frame. Kept in step with scripts/common.py LABEL_VOCABULARY; a release also
# ships its own copy in the archive, which label_names() reads in preference.
LABEL_REGIONS = ("CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b",
                 "peptide")
LABEL_NAMES = ("contact CDR1a", "contact CDR2a", "contact CDR3a",
               "contact CDR1b", "contact CDR2b", "contact CDR3b",
               "contact peptide", "contact MHC",
               "angle CDR3a", "angle CDR3b", "angle peptide")
LABEL_COLUMNS = ("contact_cdr1a", "contact_cdr2a", "contact_cdr3a",
                 "contact_cdr1b", "contact_cdr2b", "contact_cdr3b",
                 "contact_peptide", "contact_mhc",
                 "angle_cdr3a", "angle_cdr3b", "angle_peptide")
CONTACT_LABEL_ANGSTROM = 5.0

LABEL_NAMES_KEY = "__label_names"
LABEL_REGIONS_KEY = "__label_regions"
LABEL_CONTACT_KEY = "__label_contact_angstrom"

# Per-residue contact surface areas, added in release 20260908. Buried surface
# area in A^2, differential in the complex: how much of a residue would be
# re-exposed if the partner were removed from the assembled complex.
AREA_REGIONS = ("CDR3a", "CDR3b", "peptide")
AREA_PARTNERS = {"peptide": ("CDR3a", "CDR3b", "MHC"),
                 "CDR3a": ("peptide", "MHC"),
                 "CDR3b": ("peptide", "MHC")}
AREA_PARTNER_NAMES = ("CDR3a", "CDR3b", "peptide", "MHC")
AREA_COLUMNS = ("area_cdr3a", "area_cdr3b", "area_peptide", "area_mhc")
AREA_TOTAL_NAMES = ("area_partner_sum", "area_buried_total",
                    "area_unattributed", "area_tcr_total",
                    "sasa_unbound", "sasa_chain", "sasa_complex")
AREA_PROBE_RADIUS = 1.4

AREA_PARTNERS_KEY = "__area_partners"
AREA_TOTALS_KEY = "__area_totals"
AREA_REGIONS_KEY = "__area_regions"
AREA_PROBE_KEY = "__area_probe_radius"
AREA_DEFINITION_KEY = "__area_definition"

_AREA_ABSENT = (
    "this release ships no per-residue contact areas; they were added in "
    "release 20260908. Test with .has_areas before calling {}()")

_LABEL_ABSENT = (
    "this release ships no per-residue labels; they were added in release "
    "20260908. Test with .has_labels before calling {}()")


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
        self.labels_csv = os.path.join(self.path, "labels.csv")
        self.areas_csv = os.path.join(self.path, "contact_areas.csv")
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
        self._labels = None
        self._areas = None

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

    # -- per-residue labels -----------------------------------------------

    @property
    def has_labels(self):
        """True when this release carries per-residue interface labels."""
        return (os.path.exists(self.labels_csv)
                and LABEL_NAMES_KEY in self.archive)

    def _require_labels(self, caller):
        if not self.has_labels:
            raise FileNotFoundError(_LABEL_ABSENT.format(caller))

    def label_names(self):
        """The label names in matrix-column order, read from the release."""
        self._require_labels("label_names")
        return tuple(str(v) for v in self.archive[LABEL_NAMES_KEY])

    def label_regions(self):
        """The regions that carry labels, read from the release."""
        self._require_labels("label_regions")
        return tuple(str(v) for v in self.archive[LABEL_REGIONS_KEY])

    def contact_label_angstrom(self):
        """The cutoff the contact labels were thresholded at."""
        self._require_labels("contact_label_angstrom")
        return float(self.archive[LABEL_CONTACT_KEY])

    @property
    def labels(self):
        """Every labelled residue as one DataFrame, loaded once and cached.

        One row per residue of the six anchored CDR loops and the peptide,
        with the eleven boolean label columns, the partner distances and the
        normalised MHC allele fields. This is the view to group by; use
        ``label_matrix`` when you want an array aligned to a contact map.
        """
        self._require_labels("labels")
        if self._labels is None:
            frame = pd.read_csv(
                self.labels_csv, keep_default_na=False, na_values=[""],
                dtype={"resid": str, "residue_label": str, "imgt": str})
            # a filtered benchmark must not hand back the whole table
            keep = set(self._frame["folder_name"])
            self._labels = frame[frame["folder_name"].isin(keep)].reset_index(
                drop=True)
        return self._labels

    def sample_labels(self, sample):
        """The label rows of one sample, in region then position order."""
        folder = self[sample]["folder_name"]
        frame = self.labels
        return frame[frame["folder_name"] == folder].reset_index(drop=True)

    def label_residue_ids(self, sample, region):
        """'chain:resid' along the row axis of ``label_matrix``.

        Identical to ``residue_labels(sample, region, partner, "rows")`` for
        any partner whose map exists, which is what makes a label vector drop
        straight onto a contact map.
        """
        self._require_labels("label_residue_ids")
        region = ALIASES.get(region, region)
        key = "{}__{}__label_rows".format(self._prefix(sample), region)
        if key not in self.archive:
            raise KeyError(
                "no {} labels for {} in this release".format(
                    region, self._prefix(sample)))
        return [str(v) for v in self.archive[key]]

    def label_matrix(self, sample, region):
        """One region's labels as a boolean (n_residues, n_labels) array.

        Rows are that region's residues in contact-map order; columns follow
        ``label_names()``.
        """
        self._require_labels("label_matrix")
        region = ALIASES.get(region, region)
        key = "{}__{}__label_matrix".format(self._prefix(sample), region)
        if key not in self.archive:
            raise KeyError(
                "no {} labels for {} in this release".format(
                    region, self._prefix(sample)))
        if key not in self._cache:
            self._cache[key] = np.asarray(self.archive[key], dtype=bool)
        return self._cache[key]

    def label_index(self, label):
        """Column index of one label, by display name or by column name."""
        names = self.label_names()
        if label in names:
            return names.index(label)
        if label in LABEL_COLUMNS:
            return LABEL_COLUMNS.index(label)
        raise KeyError("unknown label {!r}; expected one of {}".format(
            label, names))

    def label_vector(self, sample, region, label):
        """One label along one region, as a boolean array."""
        return self.label_matrix(sample, region)[:, self.label_index(label)]

    def label_counts(self, by=None, region=None):
        """Residues carrying each label, optionally grouped.

        ``by`` names a samples.csv column ('mhc_type', 'mhc_locus',
        'group_id'); ``region`` restricts to one labelled region.
        """
        frame = self.labels
        if region is not None:
            frame = frame[frame["chain"] == ALIASES.get(region, region)]
        columns = list(LABEL_COLUMNS)
        if by is None:
            counts = frame[columns].fillna(0).astype(int).sum()
            counts.index = self.label_names()
            return counts.rename("n_residues")
        # labels.csv already carries a few of the sample columns; merging one
        # of those would suffix it away, so use it directly when it is there.
        if by not in frame.columns:
            if by not in self._frame.columns:
                raise KeyError("no column {!r} in samples.csv".format(by))
            frame = frame.merge(self._frame[["folder_name", by]],
                                on="folder_name", how="left")
        grouped = frame.groupby(by)[columns].apply(
            lambda block: block.fillna(0).astype(int).sum())
        grouped.columns = list(self.label_names())
        return grouped

    def label_agreement(self, reference, region=None, samples=None):
        """Per-label agreement of these labels against a reference release.

        ``self`` is the prediction and ``reference`` the truth. Both releases
        label the same residues of the same samples - a predicted dataset is
        built from the experimental one's own sequences and residue ids - so
        the comparison is per residue with no alignment step.

        Returns a DataFrame indexed by label with tp/fp/fn/support counts and
        precision, recall, jaccard and f1, micro-averaged over residues.
        """
        self._require_labels("label_agreement")
        reference._require_labels("label_agreement")

        keys = ["folder_name", "chain", "residue_label"]
        columns = list(LABEL_COLUMNS)
        left = self.labels[keys + columns]
        right = reference.labels[keys + columns]
        if region is not None:
            region = ALIASES.get(region, region)
            left = left[left["chain"] == region]
            right = right[right["chain"] == region]
        if samples is not None:
            keep = set(samples)
            left = left[left["folder_name"].isin(keep)]
            right = right[right["folder_name"].isin(keep)]

        merged = left.merge(right, on=keys, how="inner",
                            suffixes=("_pred", "_ref"))
        rows = []
        for name, column in zip(self.label_names(), columns):
            predicted = merged[column + "_pred"].fillna(0).astype(int) == 1
            truth = merged[column + "_ref"].fillna(0).astype(int) == 1
            tp = int((predicted & truth).sum())
            fp = int((predicted & ~truth).sum())
            fn = int((~predicted & truth).sum())
            union = tp + fp + fn
            rows.append({
                "label": name,
                "n_reference": tp + fn, "n_predicted": tp + fp,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "jaccard": tp / union if union else np.nan,
                "f1": (2 * tp / (2 * tp + fp + fn)
                       if 2 * tp + fp + fn else np.nan),
            })
        table = pd.DataFrame(rows).set_index("label")
        table.attrs["n_residues"] = len(merged)
        return table

    def label_exact_match(self, reference, samples=None):
        """Per-sample fraction of residues whose whole label set matches."""
        self._require_labels("label_exact_match")
        keys = ["folder_name", "chain", "residue_label"]
        columns = list(LABEL_COLUMNS)
        merged = self.labels[keys + columns].merge(
            reference.labels[keys + columns], on=keys, how="inner",
            suffixes=("_pred", "_ref"))
        if samples is not None:
            merged = merged[merged["folder_name"].isin(set(samples))]
        same = np.ones(len(merged), dtype=bool)
        for column in columns:
            same &= (merged[column + "_pred"].fillna(0).astype(int)
                     == merged[column + "_ref"].fillna(0).astype(int)).values
        merged = merged.assign(_same=same)
        return merged.groupby("folder_name")["_same"].mean()

    # -- per-residue contact areas -----------------------------------------

    @property
    def has_areas(self):
        """True when this release carries per-residue contact surface areas."""
        return (os.path.exists(self.areas_csv)
                and AREA_PARTNERS_KEY in self.archive)

    def _require_areas(self, caller):
        if not self.has_areas:
            raise FileNotFoundError(_AREA_ABSENT.format(caller))

    def area_partners(self):
        """The partner names in matrix-column order, read from the release."""
        self._require_areas("area_partners")
        return tuple(str(v) for v in self.archive[AREA_PARTNERS_KEY])

    def area_total_names(self):
        """The context-block column names, read from the release."""
        self._require_areas("area_total_names")
        return tuple(str(v) for v in self.archive[AREA_TOTALS_KEY])

    def area_regions(self):
        """The regions that carry areas, read from the release."""
        self._require_areas("area_regions")
        return tuple(str(v) for v in self.archive[AREA_REGIONS_KEY])

    def area_probe_radius(self):
        """The probe radius the areas were computed with, in angstrom."""
        self._require_areas("area_probe_radius")
        return float(self.archive[AREA_PROBE_KEY])

    def area_definition(self):
        """The one-line definition of the measure this release ships."""
        self._require_areas("area_definition")
        return str(self.archive[AREA_DEFINITION_KEY])

    @property
    def areas(self):
        """Every measured residue as one DataFrame, loaded once and cached.

        One row per residue of CDR3a, CDR3b and the peptide, with the buried
        area against each partner in angstrom squared, the reference SASAs and
        the attribution totals. This is the view to group by; use
        ``area_matrix`` for an array aligned to a contact map.
        """
        self._require_areas("areas")
        if self._areas is None:
            frame = pd.read_csv(
                self.areas_csv, keep_default_na=False, na_values=[""],
                dtype={"resid": str, "residue_label": str, "imgt": str})
            keep = set(self._frame["folder_name"])
            self._areas = frame[frame["folder_name"].isin(keep)].reset_index(
                drop=True)
        return self._areas

    def sample_areas(self, sample):
        """The area rows of one sample, in region then position order."""
        folder = self[sample]["folder_name"]
        frame = self.areas
        return frame[frame["folder_name"] == folder].reset_index(drop=True)

    def area_residue_ids(self, sample, region):
        """'chain:resid' along the row axis of ``area_matrix``.

        Identical to ``label_residue_ids(sample, region)`` and to the contact
        map's row labels, which is what lets an area vector drop straight onto
        either without re-indexing.
        """
        self._require_areas("area_residue_ids")
        region = ALIASES.get(region, region)
        key = "{}__{}__area_rows".format(self._prefix(sample), region)
        if key not in self.archive:
            raise KeyError("no {} areas for {} in this release".format(
                region, self._prefix(sample)))
        return [str(v) for v in self.archive[key]]

    def _area_block(self, sample, region, suffix, caller):
        self._require_areas(caller)
        region = ALIASES.get(region, region)
        key = "{}__{}__{}".format(self._prefix(sample), region, suffix)
        if key not in self.archive:
            raise KeyError("no {} areas for {} in this release".format(
                region, self._prefix(sample)))
        if key not in self._cache:
            self._cache[key] = np.asarray(self.archive[key], dtype=float)
        return self._cache[key]

    def area_matrix(self, sample, region):
        """One region's buried areas, (n_residues, n_partners) in angstrom^2.

        Rows are that region's residues in contact-map order; columns follow
        ``area_partners()``. NaN marks a partner that does not apply to this
        region, or one absent from the structure.
        """
        return self._area_block(sample, region, "area_matrix", "area_matrix")

    def area_totals(self, sample, region):
        """One region's reference and attribution block, (n_residues, 7).

        Columns follow ``area_total_names()``: the partner sum, the true total
        burial, the unattributed remainder, the whole-TCR roll-up, and the
        three reference SASAs.
        """
        return self._area_block(sample, region, "area_totals", "area_totals")

    def area_index(self, partner):
        """Column index of one partner, by display name or by column name."""
        partners = self.area_partners()
        if partner in partners:
            return partners.index(partner)
        if partner in AREA_COLUMNS:
            return AREA_COLUMNS.index(partner)
        raise KeyError("unknown partner {!r}; expected one of {}".format(
            partner, partners))

    def area_vector(self, sample, region, partner):
        """The area one region buries against one partner, per residue."""
        return self.area_matrix(sample, region)[:, self.area_index(partner)]

    def buried_area(self, region="peptide", partner=None, fill=np.nan):
        """Per-sample buried area, one 1-D array each, in angstrom squared.

        The area counterpart of ``ground_truth``, and note the **opposite
        polarity**: ``ground_truth`` returns distances where smaller means
        more important, this returns areas where *larger* means more buried.
        The metrics in ``tcrxai_benchmark.metrics`` are distance-polarity and
        will silently mis-score an area vector - negate it first.

        ``partner`` selects one partner; the default sums every partner that
        applies to the region.
        """
        self._require_areas("buried_area")
        out = []
        for sample in self.folder_names:
            try:
                matrix = self.area_matrix(sample, region)
            except KeyError:
                out.append(np.asarray([]))
                continue
            if partner is None:
                values = np.nansum(matrix, axis=1)
            else:
                values = matrix[:, self.area_index(partner)]
            if np.isfinite(fill):
                values = np.where(np.isnan(values), fill, values)
            out.append(values)
        return out

    def area_summary(self, by=None, region=None):
        """Mean and total buried area per partner, optionally grouped.

        ``by`` names a samples.csv column ('mhc_type', 'mhc_locus',
        'group_id'); ``region`` restricts to one measured region.
        """
        frame = self.areas
        if region is not None:
            frame = frame[frame["chain"] == ALIASES.get(region, region)]
        columns = list(AREA_COLUMNS)
        if by is None:
            return pd.DataFrame({
                "mean": frame[columns].mean(),
                "total": frame[columns].sum(),
                "n_residues": frame[columns].notna().sum(),
            })
        if by not in frame.columns:
            if by not in self._frame.columns:
                raise KeyError("no column {!r} in samples.csv".format(by))
            frame = frame.merge(self._frame[["folder_name", by]],
                                on="folder_name", how="left")
        return frame.groupby(by)[columns].mean()

    def area_agreement(self, reference, region=None, samples=None):
        """Per-partner agreement of these areas against a reference release.

        ``self`` is the prediction and ``reference`` the truth. Both label the
        same residues of the same samples, so the comparison is per residue
        with no alignment step.

        Returns a DataFrame indexed by ``"<region>__<partner>"`` with the
        residue count, both means, MAE, RMSE, bias and Pearson r. Read it per
        pair rather than in aggregate: buried area is dominated by the
        peptide-MHC interface, so a pooled statistic mostly reports how well
        the groove was reproduced.
        """
        self._require_areas("area_agreement")
        reference._require_areas("area_agreement")

        keys = ["folder_name", "chain", "residue_label"]
        columns = list(AREA_COLUMNS)
        left, right = self.areas[keys + columns], reference.areas[keys + columns]
        if region is not None:
            region = ALIASES.get(region, region)
            left = left[left["chain"] == region]
            right = right[right["chain"] == region]
        if samples is not None:
            keep = set(samples)
            left = left[left["folder_name"].isin(keep)]
            right = right[right["folder_name"].isin(keep)]
        merged = left.merge(right, on=keys, how="inner",
                            suffixes=("_pred", "_ref"))

        rows = []
        for row_region in self.area_regions():
            block = merged[merged["chain"] == row_region]
            if block.empty:
                continue
            for partner in AREA_PARTNERS.get(row_region, ()):
                column = AREA_COLUMNS[AREA_PARTNER_NAMES.index(partner)]
                pair = block[[column + "_pred", column + "_ref"]].dropna()
                if pair.empty:
                    continue
                predicted = pair[column + "_pred"].to_numpy()
                truth = pair[column + "_ref"].to_numpy()
                difference = predicted - truth
                correlation = (
                    float(np.corrcoef(predicted, truth)[0, 1])
                    if len(pair) > 2 and predicted.std() > 0 and truth.std() > 0
                    else np.nan)
                rows.append({
                    "pair": "{}__{}".format(row_region, partner),
                    "n_residues": len(pair),
                    "ref_mean": float(truth.mean()),
                    "pred_mean": float(predicted.mean()),
                    "mae": float(np.abs(difference).mean()),
                    "rmse": float(np.sqrt((difference ** 2).mean())),
                    "bias": float(difference.mean()),
                    "pearson": correlation,
                })
        table = pd.DataFrame(rows).set_index("pair")
        table.attrs["n_residues"] = len(merged)
        return table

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
