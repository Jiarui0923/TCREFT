# TCR-XAI Benchmark `20260908`

Ground truth for benchmarking interpretability methods on αβ TCR–peptide–MHC
complexes. **619 samples**, each with contact maps measured two ways, plus the
metrics to score predictions against them.

The premise: a residue's distance to its binding partner is a defensible
measure of how important that residue is. A method that highlights the
residues actually at the interface is doing something right.

Releases from this one on also carry **per-residue interface labels** - every
residue of the six CDR loops and the peptide says what it touches, so the
categorical statement a downstream model consumes no longer has to be
re-derived by thresholding the maps - and **per-residue contact surface
areas**, which say how much of each residue is buried, and by what.

See `schema.md` for the file formats.

## Changelog against `20260825`

| | |
|---|---|
| **Per-residue labels** | `labels.csv` and the label arrays in `contact_maps.npz`; new reader methods (below) |
| **Per-residue areas** | `contact_areas.csv` and the area arrays in `contact_maps.npz`; `samples.csv` gains `n_area_rows`, `n_buried_residues` |
| **`filter()` fix** | `filter(...).labels` returned the *whole* label table; it and `.areas` are now restricted to the subset |
| **Normalised MHC allele** | `samples.csv` gains `mhc_allele_norm`, `mhc_gene`, `mhc_locus`, `mhc_serotype`; the raw `mhc_allele` is unchanged |
| **Label counts** | `samples.csv` gains `n_label_rows`, `n_labelled_residues` |
| **`PARTNERS` fix** | `MHC_ALPHA2` and `MHC_G_BETA1` were missing, so class II groove maps that are in the archive had no `ground_truth` path. Additive fix |
| Toolkit | 1.0.0 → **1.2.0** |

Contact maps, sequences, metadata and the metrics are unchanged, so any score
computed against `20260825` still holds.

## Install

Nothing to install — the toolkit is plain NumPy, pandas and matplotlib.

```python
import sys; sys.path.insert(0, "benchmark/20260908")
from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr, brhr_by_group
```

`matplotlib` is imported only when you use `plotting`, so the metrics run
without it.

## Load the benchmark

```python
bm = TCRXAIBenchmark("benchmark/20260908")

len(bm)                     # 619
bm.dataframe                # pandas: sequences, metadata, index keys
bm.dataframe.columns        # see schema.md
bm["TCRX0001_1ao7"]         # one row, by folder_name or sample_id
bm[0]                       # or by position
```

Contact maps come back as NumPy arrays, in ångström:

```python
m = bm.contact_map("TCRX0001_1ao7", "CDR3a", "peptide")            # nearest atom
c = bm.contact_map("TCRX0001_1ao7", "CDR3a", "peptide", "ca")      # Cα
m.shape                                                             # (13, 9)
bm.residue_labels("TCRX0001_1ao7", "CDR3a", "peptide", "cols")     # ['C:1', ...]
```

Ground truth is one 1-D array per sample, **smaller meaning more important**:

```python
gt = bm.ground_truth("peptide")          # nearest atom
gt = bm.ground_truth("peptide", "ca")    # Cα
gt = bm.ground_truth("CDR3b")            # per CDR3β residue
gt = bm.ground_truth("epitope")          # QCAI alias for "peptide"
len(gt[0]) == bm[0]["len_peptide"]       # True
```

## Score a method: BRHR

**Binding Region Hit Rate** — of the residues your method ranks highest, what
fraction really sit at the interface? Introduced in
[QCAI](https://github.com/Jiarui0923/QCAI); this implementation reproduces it
exactly.

It is shaped like scikit-learn: pass ground truth and scores, get a number.

```python
gt = bm.ground_truth("peptide")
pred = my_model_importance(bm)        # list of 1-D arrays, one per sample

brhr(gt, pred)                        # array, one score per default threshold
brhr(gt, pred, top_fraction=0.3)      # a single float
brhr(gt, pred, top_fraction=0.3, return_std=True)     # (score, spread)
```

`pred` may be a list of 1-D arrays or a padded 2-D array; predictions longer
than the ground truth are truncated, so fixed-width model outputs work
unchanged.

### Two thresholds modes

By default the binding region is the **closest `top_fraction` of residues** —
the published, scale-free definition. Give `distance_threshold` to switch to an
absolute cutoff in ångström:

```python
brhr(gt, pred, top_fraction=0.3)                            # quantile (default)
brhr(gt, pred, top_fraction=0.3, distance_threshold=5.0)    # within 5 Å
```

### aBRHR and nBRHR

The same metric against the two contact definitions. They need *different*
cutoffs, because a side chain reaches further than its backbone:

```python
nbrhr(bm, pred, top_fraction=0.3)                          # nearest atom
abrhr(bm, pred, top_fraction=0.3)                          # Cα

nbrhr(bm, pred, top_fraction=0.3, distance_threshold="auto")   # 5 Å
abrhr(bm, pred, top_fraction=0.3, distance_threshold="auto")   # 8 Å
```

`"auto"` picks the cutoff appropriate to each map type, which is what makes
the two comparable — at those values they select interface regions of similar
size (56% and 49% of residues across this release).

### Smoothing

Neighbouring residues share binding surface, so scores are smoothed along the
sequence before ranking. QCAI's original is a width-3 moving average, the
default here. Both size and shape are yours to choose.

Smoothing is not free: it blurs a sharp ranking into its neighbours, so a
perfect predictor scores 0.886 rather than 1.0 at the default width. Compare
methods at one setting, and use `smooth_method="none"` when you want the raw
ranking.

```python
brhr(gt, pred, smooth_size=5, smooth_method="gaussian")
brhr(gt, pred, smooth_method="none")        # no smoothing

from tcrxai_benchmark import smooth
smooth(x, size=5, method="triangular")      # moving_average | gaussian |
                                            # triangular | none
```

### Per group

The dataset is redundant by construction — one KRAS epitope accounts for 20
samples — so a global average is dominated by whichever epitopes were solved
most often. Score per group to see where a method actually works:

```python
table = brhr_by_group(bm, pred, region="peptide", top_fraction=0.3)
table.head()
#           n_samples   brhr  representative_peptide  n_distinct_peptides
# group_id
# G001             20  0.717               VVGAVGVGK                    1
# G002             13  0.462               LLFGFPVYV                    7
# ...
# macro           619  0.541                                          ...
```

The `macro` row weights every group equally, rather than every sample.

## Interface labels

Every residue of the six anchored CDR loops and the peptide carries a label
naming what it touches:

| label | on | means |
|---|---|---|
| `contact CDR1a` … `contact CDR3b` | a **peptide** residue | within 5 Å of that loop |
| `contact peptide` | a **CDR** residue | within 5 Å of the peptide |
| `contact MHC` | either | within 5 Å of chain D or E |
| `angle CDR3a` / `angle CDR3b` | a **CDR3** residue | the loop's conserved IMGT 104 / 118 anchor |
| `angle peptide` | a **peptide** residue | the N- or C-terminal modelled residue |

A `contact` label names the residue's *partner*; an `angle` label names the
residue's own region and marks the residues that define the complex's
geometric frame — IMGT 104 is the SG atom the docking-angle calculation
builds the TCR vector from, and the peptide termini are the groove-axis
polarity vector. Distances are the minimum heavy-atom separation, at the same
5 Å cutoff the contact maps are quoted against.

**Labels are multi-valued.** A peptide residue in the middle of the groove
routinely touches three loops and the MHC at once; 22% of labelled residues
carry two or more labels, up to five.

```python
bm = TCRXAIBenchmark("benchmark/20260908")
bm.has_labels                                        # True
bm.label_names()                                     # the 11, in matrix order

bm.label_vector("TCRX0001_1ao7", "peptide", "contact CDR3a")
# array([False, False, False,  True,  True,  True, False, False, False])

bm.label_matrix("TCRX0001_1ao7", "CDR3a").shape      # (13, 11)
```

The matrix rows are the region's residues **in contact-map order**, so a label
vector drops straight onto a map with no re-indexing:

```python
m = bm.contact_map("TCRX0001_1ao7", "CDR3a", "peptide")
v = bm.label_vector("TCRX0001_1ao7", "CDR3a", "contact peptide")
assert (v == (np.nanmin(m, axis=1) <= 5.0)).all()
assert bm.label_residue_ids("TCRX0001_1ao7", "CDR3a") == \
       bm.residue_labels("TCRX0001_1ao7", "CDR3a", "peptide", "rows")
```

For anything you want to group rather than index, `bm.labels` is the whole
table as a DataFrame:

```python
bm.labels.groupby("chain")["contact_peptide"].mean()
# CDR1a 0.171  CDR2a 0.026  CDR3a 0.260  CDR1b 0.171  CDR2b 0.099  CDR3b 0.281

bm.label_counts()                    # residues per label
bm.label_counts(by="mhc_locus")      # ... grouped by MHC locus
```

### Comparing two releases

A predicted release labels the same residues of the same samples, so
agreement is per-residue with no alignment step:

```python
reference = TCRXAIBenchmark("benchmark/20260908")
predicted = TCRXAIBenchmark("benchmark/20260908_predicted/boltz2")
predicted.label_agreement(reference)       # tp/fp/fn, precision, recall, Jaccard
predicted.label_exact_match(reference)     # per-sample, whole label set
```

### Two things to know

- **`contact MHC` is the easy label.** A peptide sits in the groove, so nearly
  every peptide residue carries it. Read it next to its count, and don't let
  it dominate a macro-average over the eleven.
- **`angle peptide` is nearly always suppressed.** A contact label wins over
  an angle label, and the peptide's termini are the anchors buried in the
  groove's end pockets — so of 1,238 peptide termini only **20** keep the
  label, all of them class II, where the peptide extends out of an open
  groove. The geometric role survives regardless in the `angle_role` column of
  `labels.csv`, with `angle_suppressed` saying whether it reached `label`.
  The two CDR3 anchors sit in the variable-domain core and are never in
  contact, so those labels always survive.

## Contact surface area

The labels say *whether* a residue is at the interface. The areas say *how
much* of it is. For the three regions that carry the interface - `peptide`,
`CDR3a` and `CDR3b` - every residue carries the surface it buries against
each partner, in Å²:

| region | buries against |
|---|---|
| `peptide` | `CDR3a`, `CDR3b`, `MHC` |
| `CDR3a`, `CDR3b` | `peptide`, `MHC` |

The measure is **buried surface area, differential in the complex**:

```
area(r, X) = SASA(r | complex without X) - SASA(r | complex)
```

— how much of residue r would be re-exposed if partner X were taken out of the
assembled complex. freesasa Lee-Richards, probe 1.40 Å, 20 slices, heavy atoms
only. The free reference is the residue's **unbound module**: chains A+B for a
CDR3 residue, chain C for a peptide residue.

```python
bm = TCRXAIBenchmark("benchmark/20260908")
bm.has_areas                                          # True
bm.area_partners()                                    # matrix column order
bm.area_probe_radius()                                # 1.4

bm.area_vector("TCRX0001_1ao7", "peptide", "MHC")
# array([183.6, 161.4, 145. ,   2.1,  19.8,  68.9,  71.7,  97.8, 207.7])

bm.area_matrix("TCRX0001_1ao7", "peptide").shape      # (9, 4)
bm.area_totals("TCRX0001_1ao7", "peptide").shape      # (9, 7)
bm.buried_area("CDR3a")                               # per sample, like ground_truth
```

Rows are in the same order as `label_residue_ids` and the contact maps, so all
three are index-compatible for the three shared regions:

```python
assert bm.area_residue_ids(s, "CDR3a") == bm.label_residue_ids(s, "CDR3a")
assert bm.area_residue_ids(s, "peptide") == \
       bm.residue_labels(s, "CDR3a", "peptide", "cols")
```

`bm.areas` is the whole table as a DataFrame, and `bm.area_summary(by=...)`
groups it by any `samples.csv` column.

### Comparing two releases

```python
predicted = TCRXAIBenchmark("benchmark/20260908_predicted/boltz2")
predicted.area_agreement(bm)     # per interface: means, MAE, RMSE, bias, r
```

### Three things to know

- **`buried_area` has the opposite polarity to `ground_truth`.** Distances are
  small when a residue matters; areas are *large*. The metrics in
  `tcrxai_benchmark.metrics` are distance-polarity and will silently mis-score
  an area vector — negate it first.
- **Per-partner areas undershoot the total burial**, by 12–15% depending on
  region. A differential attributes to X only what X *alone* covers, so a
  patch two partners both cover is charged to neither; and on peptide rows
  CDR1, CDR2 and framework bury the residue without being listed as partners.
  `area_buried_total` is the true burial, `area_unattributed` the gap and
  `area_tcr_total` separates its two causes.
- **Area is not a restatement of the 5 Å labels.** Burial reaches to
  `r₁ + r₂ + 2·probe` ≈ 7.4 Å between heavy-atom centres, so 8.0% of the slots
  that bury surface carry no contact label and 2.3% of labelled contacts bury
  nothing. Restricted to slots burying ≥ 5 Å², 98.5% do carry the label.

## Subsets

```python
bm.filter(mhc_type="class_I")
bm.filter(group_id="G002")                       # one epitope family
bm.filter(tcell_species="Homo sapiens", mhc_type="class_II")
bm.groups()                                      # {group_id: [positions]}
bm.group_table()                                 # one row per group
```

A filtered benchmark behaves like the original and shares its cache, so
scoring a subset costs nothing extra.

## Figures

```python
from tcrxai_benchmark.plotting import (
    plot_contact_map, plot_importance, plot_case_study)

plot_contact_map(bm, "TCRX0001_1ao7", "CDR3a", "peptide")
plot_importance(bm, "TCRX0001_1ao7", "peptide", importance=pred[0])
fig = plot_case_study(bm, "TCRX0001_1ao7", importance=pred[0])
```

`plot_case_study` is the figure for one complex: the contact map that defines
the ground truth, the ground-truth profile against your importance over the
same residues, and a 3-D view of the region's backbone coloured by importance.
The x-axis is labelled with the peptide sequence, so a misaligned prediction is
obvious at a glance.

Pass `importance=None` to colour by ground truth instead — the quickest check
that your vector is aligned to the right residues.

### Where the 3-D panel gets its coordinates

The release stores distances, not coordinates, so that panel needs the original
entry. It is **downloaded from RCSB by PDB id** and cached under
`~/.cache/tcrxai_benchmark/pdb/`:

```python
plot_case_study(bm, "TCRX0001_1ao7", importance=pred[0])   # fetches 1ao7
plot_case_study(bm, sample, cache_dir="/data/pdb")         # cache elsewhere
plot_case_study(bm, sample, structure=False)               # skip the download
plot_case_study(bm, sample, structure_dir="data/tcrxai")   # use local builds
```

Residues are selected using the deposition's **own** chain ids from
`samples.csv` (`chain_alpha`…`chain_mhc_b`), so a multi-copy entry picks the
chains belonging to *that* sample — the four copies of `8v4z` pull peptide
chains C, H, M and R respectively. Entries with no legacy PDB file fall back to
mmCIF automatically. If an entry cannot be retrieved the figure keeps the first
two panels.

```python
from tcrxai_benchmark.plotting import fetch_structure, region_backbone
fetch_structure("1ao7")                       # -> cached path
region_backbone(bm, sample, "peptide", "CDR3a", "peptide", "cols")   # (n, 3)
```

## Worked example

```python
import numpy as np, sys
sys.path.insert(0, "benchmark/20260908")
from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr

bm = TCRXAIBenchmark("benchmark/20260908")
gt = bm.ground_truth("peptide")

# sanity check: rank residues by true proximity and BRHR is 1.0; rank them
# backwards and it is 0.0. Smoothing is switched off here - a width-3 kernel
# blurs a perfect ranking into its neighbours and costs about 0.11.
perfect   = [-g for g in gt]
reversed_ = [ g for g in gt]
print(brhr(gt, perfect,   top_fraction=0.25, smooth_method="none"))  # 1.0
print(brhr(gt, reversed_, top_fraction=0.25, smooth_method="none"))  # 0.0
print(brhr(gt, perfect,   top_fraction=0.25))                        # 0.886

# your method, both contact definitions
pred = [np.random.rand(n) for n in bm.dataframe["len_peptide"]]
print("nBRHR", nbrhr(bm, pred, top_fraction=0.3, distance_threshold="auto"))
print("aBRHR", abrhr(bm, pred, top_fraction=0.3, distance_threshold="auto"))
```

## Caveats

- **22 samples have a TCR that never reaches its peptide** (every CDR beyond
  10 Å) — crystal-packing copies rather than productive complexes. They are
  kept, since their contact maps are still correct, but they will depress any
  score. Filter them on `bm.ground_truth("peptide")` if you want them out.
- **Groups are uneven**, from 1 to 20 samples. Prefer `brhr_by_group` over a
  global mean when comparing methods.
- Ground truth is **proximity, not causality**. A residue can matter without
  touching the peptide, and this benchmark will not credit that.
