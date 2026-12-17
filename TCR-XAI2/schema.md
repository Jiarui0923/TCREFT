# TCR-XAI Benchmark `20260825` — Schema

A frozen release of interpretability ground truth for αβ TCR–peptide–MHC
complexes: **619 samples**, each with contact maps measured two ways.

Two data files, and a toolkit that reads them:

| File | Contents |
|---|---|
| `contact_maps.npz` | every contact map, compressed, keyed by sample |
| `samples.csv` | one row per sample: input sequences, index keys, metadata |
| `tcrxai_benchmark/` | the reader, metrics and plots (see `README.md`) |

The release is self-contained — nothing in it points back at the pipeline that
built it.

---

## `contact_maps.npz`

A single `numpy.savez_compressed` archive. Entries are keyed
`<prefix>__<REGION_A>__<REGION_B>__<field>`, where `<prefix>` is the
`map_key_prefix` column of `samples.csv`:

| Field | dtype | Meaning |
|---|---|---|
| `nearest` | float32 `[len(A), len(B)]` | minimum **heavy-atom** separation, ångström |
| `ca` | float32 `[len(A), len(B)]` | **Cα-to-Cα** separation, ångström |
| `rows` | unicode `[len(A)]` | author residue labels of region A, `chain:resid` |
| `cols` | unicode `[len(B)]` | author residue labels of region B |

```python
import numpy as np
z = np.load("contact_maps.npz")
z["TCRX0001_1ao7__CDR3a__peptide__nearest"]     # (13, 9)
z["TCRX0001_1ao7__CDR3a__peptide__ca"]          # (13, 9)
```

**Axis order is `[region_A × region_B]`** — rows are the first-named region.
Note this is the transpose of the convention in QCAI's
`TCRpMHCSurfaceBenchmark`, which stores `[peptide × CDR]`. The toolkit reduces
along the correct axis for you; if you index the archive directly, mind the
orientation.

**No cutoff is applied.** Every residue pair is stored at its real distance, so
a pair that never approaches its partner is recorded as the distance it
actually is. `NaN` marks a distance that could not be measured — a residue with
no modelled Cα, in the `ca` matrix.

**The two definitions differ systematically.** A side chain reaches further
than its backbone, so `ca ≥ nearest` for every pair; across this release the
median CDR3β-to-peptide distance is 2.9 Å by nearest atom and 5.5 Å by Cα.
Contact cutoffs must differ to match: ≈5 Å nearest-atom, ≈8 Å Cα.

### Which maps exist

Ten per sample, covering the peptide's interfaces:

- `CDR1a`, `CDR2a`, `CDR3a`, `CDR1b`, `CDR2b`, `CDR3b` → `peptide`
- `peptide` → `MHC_A`, `MHC_B`, and the groove sub-domains
  (`MHC_G_ALPHA1`, `MHC_G_ALPHA2` for class I; `MHC_ALPHA2`, `MHC_G_BETA1`
  for class II)

Maps are stored one way round only. `MHC_B` is β2-microglobulin in class I and
the MHC-II β subunit in class II, so it contacts the peptide only in class II.

---

## `samples.csv`

One row per sample, 40 columns. Empty means not available, never zero.

### Identity and indexing

| Column | Meaning |
|---|---|
| `sample_id` | `TCRX####`, stable across releases |
| `folder_name` | `TCRX####_<pdb>[_<chains>]`, unique |
| `map_key_prefix` | prefix for this sample's keys in the npz (equals `folder_name`) |
| `group_id` | sequence group `G###` — samples sharing an epitope and similar CDR3s |
| `n_contact_maps` | how many maps this sample contributes |

### Input sequences

The model inputs. All use the 20 standard one-letter codes.

`peptide_seq`, `cdr1a_seq`, `cdr2a_seq`, `cdr3a_seq`, `cdr1b_seq`,
`cdr2b_seq`, `cdr3b_seq`, `alpha_seq`, `beta_seq`, `mhc_a_seq`, `mhc_b_seq`

CDR sequences are the **anchored IMGT** form (the familiar `C…F` for CDR3) and
are read off the structure, so they contain exactly the residues the maps
describe. The chain sequences are the full modelled chains.

### Region lengths

`len_peptide`, `len_cdr1a`, `len_cdr2a`, `len_cdr3a`, `len_cdr1b`,
`len_cdr2b`, `len_cdr3b`, `len_mhc_a`, `len_mhc_b`

Each equals the corresponding map dimension, so a prediction can be shaped
before any array is loaded.

### Metadata

| Column | Meaning |
|---|---|
| `mhc_allele` | e.g. `HLA-A*02` |
| `mhc_type` | `class_I` or `class_II` |
| `tcell_type` | always `abTCR` |
| `tcell_species`, `peptide_species`, `mhc_species` | organism, normalised |
| `pdb_id` | source PDB entry, lowercase |
| `source_chains` | the deposition's chain ids in the order **alpha, beta, peptide, mhc_a, mhc_b**, space separated, `-` where absent |
| `chain_alpha`, `chain_beta`, `chain_peptide`, `chain_mhc_a`, `chain_mhc_b` | the same ids, separately |
| `resolution` | ångström |
| `method` | `X-RAY DIFFRACTION`, `ELECTRON MICROSCOPY`, … |

Chain ids are the **deposition's own**, which are case-sensitive and can be
multi-character (`AAA`). Inside the maps, residue labels use these ids.

---

## Ground truth

The benchmark's ground truth for a region is, per residue, the **minimum
distance to its binding partner** — so **smaller means more important**.

| Region | Partner |
|---|---|
| `peptide` | CDR3α and CDR3β together |
| `CDR1a` … `CDR3b` | the peptide |
| `MHC_A`, `MHC_B`, groove sub-domains | the peptide |

QCAI's names are accepted as aliases: `epitope` → `peptide`, `alpha` →
`CDR3a`, `beta` → `CDR3b`. This matches how QCAI's `TCRpMHCSurfaceBenchmark`
derives its vectors, so predictions written against that benchmark transfer
directly.

```python
from tcrxai_benchmark import TCRXAIBenchmark
bm = TCRXAIBenchmark(".")
bm.ground_truth("peptide")              # nearest-atom, per sample
bm.ground_truth("peptide", metric="ca") # Cα
```

---

## Coordinates

The release holds **distances, not coordinates**. Anything needing 3-D
positions — the case-study figure, for instance — downloads the deposited entry
from RCSB by `pdb_id` and caches it, rather than assuming the pipeline that
built the release is sitting alongside. Residues are selected by the
deposition's own chain ids from `samples.csv`, so multi-copy entries resolve to
the right copy.

## Provenance

Built by `scripts/make_benchmark.py` from `data/tcrxai/`, whose own schema is
documented in the repository's `schema.md`. Distances come from
`scripts/contact_maps.py`; groups from `scripts/group_samples.py`.
