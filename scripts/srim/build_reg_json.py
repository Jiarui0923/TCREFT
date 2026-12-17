"""Build the TCR-SRIM structure-regularization JSON + embedding store from the TRAIN split."""
from __future__ import annotations

import json
import os
from itertools import chain

import numpy as np

from srim_common import load_release

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPLIT = os.path.join(ROOT, "TCRXAI_split")
OUT = os.path.join(SPLIT, "reg")
PAD = 22
ESM_ID = "facebook/esm2_t6_8M_UR50D"


def trim(s):
    s = str(s)
    return s[1:-1] if len(s) > 2 else s


def epi_cdr_map(bm, folder, region):
    """Epitope x (trimmed CDR3) nearest-atom map, NaN->0, padded to (PAD, PAD)."""
    try:
        m = np.asarray(bm.contact_map(folder, region, "peptide", "nearest"), dtype=float)
    except Exception:  # noqa: BLE001
        return None
    m = np.nan_to_num(m.T, nan=0.0)          # -> (epi, cdr3_full)
    if m.shape[1] > 2:
        m = m[:, 1:-1]                       # trim leading C / trailing F of the CDR3 axis
    out = np.zeros((PAD, PAD), dtype=float)
    r, c = min(m.shape[0], PAD), min(m.shape[1], PAD)
    out[:r, :c] = m[:r, :c]
    return out


def resolution(row):
    for col in ("resolution", "proxy_resolution"):
        if col in row and str(row[col]) not in ("", "nan"):
            try:
                v = float(row[col])
                if np.isfinite(v) and v > 0:
                    return v
            except (ValueError, TypeError):
                pass
    return 3.0


def main():
    split = json.load(open(os.path.join(SPLIT, "split.json")))
    train = set(split["train"])
    os.makedirs(OUT, exist_ok=True)

    sources = [("crystal", os.path.join(SPLIT, "train", "labeled"))]
    pred_root = os.path.join(SPLIT, "train", "predicted")
    if os.path.isdir(pred_root):
        for p in sorted(os.listdir(pred_root)):
            sources.append((p, os.path.join(pred_root, p)))

    records = []
    for name, path in sources:
        if not os.path.exists(os.path.join(path, "samples.csv")):
            continue
        bm = load_release(path)
        df = bm.dataframe
        for _, row in df.iterrows():
            folder = row["folder_name"]
            if folder not in train:
                continue
            ae = epi_cdr_map(bm, folder, "CDR3a")
            be = epi_cdr_map(bm, folder, "CDR3b")
            if ae is None or be is None:
                continue
            records.append({
                "tcr.a.cdr3.aa": trim(row["cdr3a_seq"]),
                "tcr.b.cdr3.aa": trim(row["cdr3b_seq"]),
                "epi.aa": str(row["peptide_seq"]),
                "lab.binder": True,
                "lab.cm.epi.cdr3a": ae.tolist(),
                "lab.cm.epi.cdr3b": be.tolist(),
                "lab.resolution": resolution(row),
                "met.identfy": name,
                "ref.pdb": str(row.get("pdb_id", "")),
            })
        print(f"  [{name}] records so far: {len(records)}", flush=True)

    with open(os.path.join(OUT, "train.json"), "w") as fh:
        json.dump(records, fh)
    print(f"[reg] wrote {len(records)} combined records -> {OUT}/train.json", flush=True)

    # per-structure-source reg sets (one run per source): crystal + each predictor separately
    by_src = {}
    for r in records:
        by_src.setdefault(r["met.identfy"], []).append(r)
    for src, recs in sorted(by_src.items()):
        d = os.path.join(OUT, src)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "train.json"), "w") as fh:
            json.dump(recs, fh)
        print(f"  [{src}] {len(recs)} records -> {src}/train.json", flush=True)

    # embedding store for every sequence used (fixed length {PAD}, matching the existing store);
    # shared by the combined and per-source reg sets. Skip if already built.
    if os.path.exists(os.path.join(OUT, "embeddings", "esm2_t6_8M_UR50D", "index.json")):
        print("[reg] embedding store exists, skip", flush=True)
        return
    groups = {
        "epi.aa": sorted({r["epi.aa"] for r in records}),
        "tcr.a.cdr3.aa": sorted({r["tcr.a.cdr3.aa"] for r in records}),
        "tcr.b.cdr3.aa": sorted({r["tcr.b.cdr3.aa"] for r in records}),
    }
    seqs = list(chain(*groups.values()))
    print(f"[reg] embedding {len(seqs)} sequences with {ESM_ID} ...", flush=True)
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ESM_ID)
    model = EsmForMaskedLM.from_pretrained(ESM_ID).to(dev).eval()
    H, M = [], []
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            b = seqs[i:i + 128]
            inp = tok(b, return_tensors="pt", padding="max_length", max_length=PAD,
                      truncation=True).to(dev)
            out = model(**inp, output_hidden_states=True)
            H.append(out.hidden_states[-1].cpu())
            M.append(inp["attention_mask"].cpu())
    store = os.path.join(OUT, "embeddings", "esm2_t6_8M_UR50D")
    os.makedirs(store, exist_ok=True)
    torch.save(torch.cat(H).float(), os.path.join(store, "hidden_states.pt"))
    torch.save(torch.cat(M).float(), os.path.join(store, "attention_mask.pt"))
    with open(os.path.join(store, "index.json"), "w") as fh:
        json.dump(groups, fh, indent=2)
    print(f"[reg] wrote embedding store ({len(seqs)} seqs) -> {store}", flush=True)


if __name__ == "__main__":
    main()
