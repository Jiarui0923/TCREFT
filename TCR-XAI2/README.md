# TCR-XAI Benchmark `20260825`

Ground truth for benchmarking interpretability methods on αβ TCR–peptide–MHC
complexes. **619 samples**, each with contact maps measured two ways, plus the
metrics to score predictions against them.

The premise: a residue's distance to its binding partner is a defensible
measure of how important that residue is. A method that highlights the
residues actually at the interface is doing something right.

See `schema.md` for the file formats.

## Install

Nothing to install — the toolkit is plain NumPy, pandas and matplotlib.

```python
import sys; sys.path.insert(0, "benchmark/20260825")
from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr, brhr_by_group
```

`matplotlib` is imported only when you use `plotting`, so the metrics run
without it.

## Load the benchmark

```python
bm = TCRXAIBenchmark("benchmark/20260825")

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
sys.path.insert(0, "benchmark/20260825")
from tcrxai_benchmark import TCRXAIBenchmark, brhr, nbrhr, abrhr

bm = TCRXAIBenchmark("benchmark/20260825")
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
