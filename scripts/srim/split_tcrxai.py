"""Build a similarity-clustered 1:1 train/test split of the TCR-XAI benchmark and materialize it."""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd

from srim_common import cmap_dist, load_release, padded_cmaps, seq_dist, seq_key

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL = os.path.join(ROOT, "TCR-XAI2", "20260908")
PRED_ROOT = os.path.join(ROOT, "TCR-XAI2", "20260908_predicted")
OUT = os.path.join(ROOT, "TCRXAI_split")


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def build_clusters(df, bm, seq_thr, cmap_thr):
    """Union-find clustering of the samples; returns list of clusters (each a list of row idx)."""
    n = len(df)
    folders = df["folder_name"].tolist()
    seqs = [seq_key(df.iloc[i]) for i in range(n)]
    cmaps = [padded_cmaps(bm, f) for f in folders]
    X = np.stack([np.concatenate([c["CDR3a"].ravel(), c["CDR3b"].ravel()]) for c in cmaps])
    groups = df["group_id"].tolist()

    uf = _UF(n)
    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    for idxs in by_group.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    for i in range(n):
        d = X - X[i]
        valid = np.isfinite(d)
        cnt = valid.sum(axis=1)
        sq = np.where(valid, d * d, 0.0).sum(axis=1)
        rm = np.where(cnt > 0, np.sqrt(sq / np.maximum(cnt, 1)), np.inf)
        for j in range(i + 1, n):
            if uf.find(i) == uf.find(j):
                continue
            if rm[j] <= cmap_thr or seq_dist(seqs[i], seqs[j]) <= seq_thr:
                uf.union(i, j)

    clusters = {}
    for i in range(n):
        clusters.setdefault(uf.find(i), []).append(i)
    return list(clusters.values())


def assign_split(clusters):
    """Greedily assign whole clusters to train/test to balance sample count ~1:1."""
    order = sorted(clusters, key=len, reverse=True)
    train, test, nt, ns = [], [], 0, 0
    for cl in order:
        if nt <= ns:
            train += cl; nt += len(cl)
        else:
            test += cl; ns += len(cl)
    return sorted(train), sorted(test)


def _filter_csv(src, dst, folder_set):
    if not os.path.exists(src):
        return
    d = pd.read_csv(src, keep_default_na=False, na_values=[""])
    col = "folder_name" if "folder_name" in d.columns else "sample_id"
    d[d[col].isin(folder_set)].to_csv(dst, index=False)


def _filter_npz(src, dst, folder_set):
    z = np.load(src, allow_pickle=False)
    keep = {k: z[k] for k in z.keys()
            if k.startswith("__") or k.split("__")[0] in folder_set}
    np.savez_compressed(dst, **keep)


def materialize(src_dir, dst_dir, folder_set, force=False):
    """Write a filtered release (toolkit + csvs + npz) for `folder_set` into `dst_dir`."""
    if os.path.exists(os.path.join(dst_dir, "samples.csv")) and not force:
        return "skip"
    os.makedirs(dst_dir, exist_ok=True)
    tk = os.path.join(dst_dir, "tcrxai_benchmark")
    if not os.path.isdir(tk):
        shutil.copytree(os.path.join(src_dir, "tcrxai_benchmark"), tk)
    for extra in ("README.md", "schema.md", "group_sec_map.json"):
        s = os.path.join(src_dir, extra)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(dst_dir, extra))
    for csv in ("samples.csv", "labels.csv", "contact_areas.csv"):
        _filter_csv(os.path.join(src_dir, csv), os.path.join(dst_dir, csv), folder_set)
    _filter_npz(os.path.join(src_dir, "contact_maps.npz"),
                os.path.join(dst_dir, "contact_maps.npz"), folder_set)
    return "wrote"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-thr", type=int, default=3)
    ap.add_argument("--cmap-thr", type=float, default=2.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bm = load_release(REAL)
    df = bm.dataframe.reset_index(drop=True)
    clusters = build_clusters(df, bm, args.seq_thr, args.cmap_thr)
    tr_idx, te_idx = assign_split(clusters)
    train = sorted(df.iloc[tr_idx]["folder_name"])
    test = sorted(df.iloc[te_idx]["folder_name"])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "split.json"), "w") as fh:
        json.dump({"seq_thr": args.seq_thr, "cmap_thr": args.cmap_thr,
                   "n_clusters": len(clusters), "n_train": len(train), "n_test": len(test),
                   "train": train, "test": test}, fh, indent=2)
    print(f"[split] {len(clusters)} clusters -> train {len(train)} / test {len(test)}", flush=True)

    sources = [("labeled", REAL)]
    for p in sorted(os.listdir(PRED_ROOT)):
        d = os.path.join(PRED_ROOT, p)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "contact_maps.npz")):
            sources.append((os.path.join("predicted", p), d))

    for split_name, folders in (("train", set(train)), ("test", set(test))):
        for sub, src in sources:
            dst = os.path.join(OUT, split_name, sub)
            status = materialize(src, dst, folders, force=args.force)
            print(f"  {split_name}/{sub}: {status}", flush=True)
    print("[split] done", flush=True)


if __name__ == "__main__":
    main()
