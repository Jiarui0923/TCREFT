# TCR-XAI Benchmark `20260908` — Schema

A frozen release of interpretability ground truth for αβ TCR–peptide–MHC
complexes: **619 samples**, each with contact maps measured two ways.

Four data files, and a toolkit that reads them:

| File | Contents |
|---|---|
| `contact_maps.npz` | every contact map, label matrix and area matrix, compressed, keyed by sample |
| `samples.csv` | one row per sample: input sequences, index keys, metadata |
| `labels.csv` | one row per labelled residue: what it touches, and how far |
| `contact_areas.csv` | one row per measured residue: how much it buries, and against what |
| `label_failures.csv`, `area_failures.csv` | samples whose annotation is incomplete, with the reason |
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
| `mhc_allele` | e.g. `HLA-A*02`, as the sources give it |
| `mhc_allele_norm`, `mhc_gene`, `mhc_locus`, `mhc_serotype` | format-canonicalised; see the allele columns of `labels.csv` |
| `mhc_type` | `class_I` or `class_II` |
| `tcell_type` | always `abTCR` |
| `tcell_species`, `peptide_species`, `mhc_species` | organism, normalised |
| `pdb_id` | source PDB entry, lowercase |
| `source_chains` | the deposition's chain ids in the order **alpha, beta, peptide, mhc_a, mhc_b**, space separated, `-` where absent |
| `chain_alpha`, `chain_beta`, `chain_peptide`, `chain_mhc_a`, `chain_mhc_b` | the same ids, separately |
| `resolution` | ångström |
| `method` | `X-RAY DIFFRACTION`, `ELECTRON MICROSCOPY`, … |
| `n_label_rows` | labelled residues this sample contributes to `labels.csv` |
| `n_labelled_residues` | how many of those carry at least one label |
| `n_area_rows` | measured residues this sample contributes to `contact_areas.csv` |
| `n_buried_residues` | how many of those bury any surface at all |

Chain ids are the **deposition's own**, which are case-sensitive and can be
multi-character (`AAA`). Inside the maps, residue labels use these ids.

---

## Label arrays in `contact_maps.npz`

Two arrays per sample and labelled region, in the same key grammar as the
maps:

| Key | dtype | Meaning |
|---|---|---|
| `<prefix>__<region>__label_rows` | unicode `[n]` | author residue labels, `chain:resid` |
| `<prefix>__<region>__label_matrix` | uint8 `[n, 11]` | one column per label, in `__label_names` order |

`<region>` is one of `CDR1a CDR2a CDR3a CDR1b CDR2b CDR3b peptide`.

Three globals describe the block, so a release states its own vocabulary
rather than relying on the reader's copy. Sample keys all begin `TCRX`, so a
leading `__` cannot collide:

| Key | dtype | Meaning |
|---|---|---|
| `__label_names` | unicode `[11]` | the label names, in matrix-column order |
| `__label_regions` | unicode `[7]` | the regions that carry labels |
| `__label_contact_angstrom` | float32 | the cutoff the contact labels used, 5.0 |

```python
z = np.load("contact_maps.npz")
z["TCRX0001_1ao7__CDR3a__label_matrix"]     # (13, 11) uint8
z["TCRX0001_1ao7__CDR3a__label_rows"]       # ['A:90', 'A:91', ...]
z["__label_names"][2]                        # 'contact CDR3a'
```

`label_rows` duplicates the `__rows` array of that region's contact maps on
purpose: it lets a reader check alignment without loading a map, and it keeps
the labels addressable for a region whose map pair is absent.

### Label alignment

The contract the whole block rests on, and what `validate.py` asserts:

```
label_matrix(s, R).shape[0]
  == len(label_residue_ids(s, R))
  == len(residue_labels(s, R, partner, "rows"))
  == contact_map(s, R, partner).shape[0]

label_residue_ids(s, R) == residue_labels(s, R, partner, "rows")
```

---

## `labels.csv`

One row per residue of the six anchored CDR loops and the peptide — 43,848
rows over 619 samples, about 71 per sample. Concatenation of the per-sample
`labels.csv` files in `data/tcrxai/<sample>/`, in `sample_id` order.

| Column | Type | Meaning |
|---|---|---|
| `sample_id`, `folder_name`, `pdb_id` | str | identity, repeated per row so the table stands alone |
| `chain` | str | the **region**: `CDR1a`…`CDR3b` or `peptide` |
| `chain_id` | str | the structure chain the residue lives in, `A`/`B`/`C` |
| `resid` | str | author residue id within that chain, may carry an insertion code (`100A`) |
| `residue_label` | str | `chain_id:resid` — the join key, byte-identical to the map `rows` |
| `resname` | str | one-letter code |
| `position` | int | 0-based index within the region, i.e. the contact-map row index |
| `imgt` | int | IMGT number where known; blank for the peptide and for chains built under the `TCR3D_match` scheme |
| `mhc_type` | str | `class_I` or `class_II` |
| `mhc_allele` | str | as the sources give it |
| `mhc_allele_norm`, `mhc_gene`, `mhc_locus`, `mhc_serotype` | str | format-canonicalised; see below |
| `label` | str | the full label set, `\|`-joined; empty when the residue touches nothing |
| `n_labels` | int | how many |
| `contact_cdr1a` … `contact_cdr3b`, `contact_peptide`, `contact_mhc` | 0/1 | one column per contact label; **blank** on a row where the label cannot apply — a residue is not its own partner |
| `angle_cdr3a`, `angle_cdr3b`, `angle_peptide` | 0/1 | the angle labels |
| `d_peptide`, `d_mhc` | float | Å to that partner, minimum heavy-atom separation, 2 dp |
| `d_cdr1a` … `d_cdr3b` | float | Å to each loop — **peptide rows only** |
| `d_min`, `nearest_partner` | float, str | the closest partner and its distance |
| `angle_role` | str | `cdr3_anchor_104`, `cdr3_anchor_118`, `peptide_n_term`, `peptide_c_term`, or blank |
| `angle_suppressed` | 0/1 | whether a contact label displaced the angle label from `label` |

**The invariant**: `label` equals the `\|`-joined display names of exactly the
boolean columns set to 1, in vocabulary order. `validate.py` checks it row by
row.

**Ragged by design.** `d_cdr*` is filled only on peptide rows and `d_peptide`
only on CDR rows, mirroring the partner sets: a CDR loop's partners are the
peptide and the MHC, and a peptide residue's partners are the six loops and
the MHC.

**Distances are stored to 2 dp**, so a value printed as `5.00` could be
anything in [4.995, 5.005) and its label is not decidable from the stored
figure alone. The labels were thresholded on the full-precision value.

### The allele columns

The sources supply allele names in several conventions at once — `HLA-A*02`
beside `HLA-DQ8`, `I-Ab` beside `H2-Aa` — so the format is canonicalised and
two grouping keys are exposed. Nothing is invented: a serotype stays a
serotype, because expanding `HLA-DQ8` to its DQA1/DQB1 allele pair needs
curated data this dataset does not hold.

| Column | `HLA-A*02` | `HLA-DQ8` | `HLA-E` | `I-Ab` | `H2-Db` |
|---|---|---|---|---|---|
| `mhc_allele_norm` | `HLA-A*02` | `HLA-DQ8` | `HLA-E*01` | `I-Ab` | `H2-Db` |
| `mhc_gene` | `HLA-A` | *(blank)* | `HLA-E` | *(blank)* | `H2-D` |
| `mhc_locus` | `HLA-A` | `HLA-DQ` | `HLA-E` | `H2-A` | `H2-D` |
| `mhc_serotype` | `02` | `DQ8` | `01` | `b` | `b` |

- **`mhc_locus` is the key to group on.** It is what collapses `HLA-E`
  against `HLA-E*01`, and the murine `I-Ab` against `H2-Aa`, onto one value.
  14 loci cover all 619 samples.
- **`mhc_gene` is filled only where the raw string names a gene**, so it is
  blank for the class II serotypes and for the `I-A*`/`I-E*` forms.
- `HLA-E` → `HLA-E*01` is the one place a missing field is padded rather than
  reformatted: IMGT/HLA has a single HLA-E allele group, so the two names
  denote the same molecule.
- `H2-Aa` is ambiguous — it may name the I-A α-chain gene or haplotype *a* —
  so only its locus is asserted.

---

## Area arrays in `contact_maps.npz`

Three arrays per sample and measured region, same key grammar as the maps and
the labels:

| Key | dtype | Meaning |
|---|---|---|
| `<prefix>__<region>__area_rows` | unicode `[n]` | author residue labels, `chain:resid` |
| `<prefix>__<region>__area_matrix` | float32 `[n, 4]` | buried Å² per partner, in `__area_partners` order |
| `<prefix>__<region>__area_totals` | float32 `[n, 7]` | the reference block, in `__area_totals` order |

`<region>` is one of `CDR3a CDR3b peptide`. NaN marks a partner that does not
apply to the region, or one absent from the structure.

Five globals describe the block:

| Key | dtype | Meaning |
|---|---|---|
| `__area_partners` | unicode `[4]` | `CDR3a CDR3b peptide MHC`, the matrix column order |
| `__area_totals` | unicode `[7]` | the context-block column order |
| `__area_regions` | unicode `[3]` | the regions that carry areas |
| `__area_probe_radius` | float64 | 1.4, the probe the SASA used |
| `__area_definition` | unicode | the measure, in one sentence |

```python
z = np.load("contact_maps.npz")
z["TCRX0001_1ao7__peptide__area_matrix"]    # (9, 4) float32
z["__area_partners"][3]                      # 'MHC'
float(z["__area_probe_radius"])              # 1.4
```

`area_rows` duplicates `label_rows` for the three shared regions, so the
alignment can be checked without loading the labels and the areas stay
addressable when the label stage never ran.

---

## `contact_areas.csv`

One row per residue of `CDR3a`, `CDR3b` and the peptide — 23,145 rows over 619
samples. The concatenation of the per-sample `contact_areas.csv` files, in
`sample_id` order.

The first sixteen columns are identical to `labels.csv`, so the two tables
join on `(folder_name, chain, residue_label)`.

| Column | Type | Meaning |
|---|---|---|
| `sample_id`, `folder_name`, `pdb_id` | str | identity, repeated per row |
| `chain` | str | the **region**: `CDR3a`, `CDR3b` or `peptide` |
| `chain_id`, `resid`, `residue_label`, `resname`, `position`, `imgt` | | as in `labels.csv` |
| `mhc_type`, `mhc_allele`, `mhc_allele_norm`, `mhc_gene`, `mhc_locus`, `mhc_serotype` | str | as in `labels.csv` |
| `area_cdr3a`, `area_cdr3b` | float | Å² buried against each CDR3 — **peptide rows only** |
| `area_peptide` | float | Å² buried against the peptide — **CDR3 rows only** |
| `area_mhc` | float | Å² buried against chains D+E — every row |
| `area_partner_sum` | float | the non-blank `area_*` summed |
| `area_buried_total` | float | `sasa_unbound − sasa_complex`, the true burial |
| `area_unattributed` | float | `area_buried_total − area_partner_sum`, the gap |
| `area_tcr_total` | float | Å² buried against chains A+B — **peptide rows only** |
| `area_max`, `top_partner`, `n_partners` | | the largest area, which partner, and how many are non-zero |
| `sasa_unbound` | float | SASA in the unbound module: chains A+B for a CDR3 row, chain C for a peptide row |
| `sasa_chain` | float | SASA with only the residue's own chain present — the Vα/Vβ packing diagnostic |
| `sasa_complex` | float | SASA in the assembled five-chain complex |

**The measure.** `area(r, X) = SASA(r | complex without X) − SASA(r | complex)`
— how much of r would be re-exposed if X were removed from the assembled
complex. freesasa Lee-Richards, probe 1.40 Å, 20 slices, heavy atoms only
(15 entries deposit explicit hydrogens; they are excluded, matching what the
contact maps measure over). Removing `CDR3a` removes that loop only, leaving
the rest of chain A in place.

**The reference is the unbound module, not the own chain.** Chain A alone
still exposes the whole Vα/Vβ packing face that CDR3 sits on, which would
charge two thirds of a CDR3 residue's burial to domain packing rather than to
pMHC engagement. `sasa_chain` keeps that number available.

**Invariants**, all asserted by `scripts/validate.py`:

```
area_<partner>     >= 0
area_partner_sum   == sum of the non-blank area_<partner>
area_partner_sum   <= area_buried_total          (so area_unattributed >= 0)
sasa_complex       <= sasa_unbound
area_cdr3a + area_cdr3b <= area_tcr_total        (peptide rows)
```

Values are stored to 2 dp, so comparisons carry a 0.02 tolerance. Blank and
`0.00` differ and both are meaningful: blank means the partner does not apply
to this region or is absent from the structure; `0.00` means it is present and
buries nothing.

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
