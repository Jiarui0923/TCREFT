"""TCR-SRIM (TCR-EMLR) adaptor."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import torch

from ..interps.base import entry, normalise
from ..utils.paths import register_model_paths
from ..utils.seeding import seed_everything
from .base import ModelAdaptor

_MAPPING = {
    "lab.binder": "labels",
    "tcr.a.cdr3.aa.hidden.states": "hidden_states_a",
    "tcr.a.cdr3.aa.attention.mask": "attention_mask_a",
    "tcr.b.cdr3.aa.hidden.states": "hidden_states_b",
    "tcr.b.cdr3.aa.attention.mask": "attention_mask_b",
    "epi.aa.hidden.states": "hidden_states_e",
    "epi.aa.attention.mask": "attention_mask_e",
}
_EMB_KEYS = ["tcr.a.cdr3.aa", "tcr.b.cdr3.aa", "epi.aa"]


class TCRSRIMAdaptor(ModelAdaptor):
    name = "tcr-srim"
    supported_methods = ["tcrsrim_contactmap"]

    def __init__(self, cfg, plm="esm2_t6_8M_UR50D", structure_reg=False,
                 model_config=None, label_balance=None, **kwargs):
        super().__init__(cfg, **kwargs)
        register_model_paths(cfg, ["tcr-srim"])
        self.root = cfg.path("models", "tcr-srim")
        self.plm = plm
        self.structure_reg = structure_reg
        self.model_name = ("ContactAreaRegularizeClassifier" if structure_reg
                           else "ContactAreaClassifier")
        self.model_config = model_config or {
            "sample_distances": [0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
            "num_heads": 1, "dropout": 0.2, "chain_weights": [0.5, 0.5],
            "label_balance": [0.2175, 0.7825]}
        # inverse-frequency class weights [neg, pos]; keep the schedule short (~10 epochs) or the
        # contact-area score collapses to a constant.
        if label_balance is not None:
            self.model_config = {**self.model_config, "label_balance": label_balance}
        self._cmaps = {}  # cache for record_extra, keyed by row index

    # ------------------------------------------------------------------ paths/data
    def _emb_path(self, tracked=False):
        sub = os.path.join("embeddings", "tcrxai", self.plm) if tracked \
            else os.path.join("embeddings", self.plm)
        return os.path.join(self.root, sub)

    def _write_data_csv(self, df, path):
        pd.DataFrame({
            "tcr.a.cdr3.aa": df["cdr3_TRA"].astype(str).to_numpy(),
            "tcr.b.cdr3.aa": df["cdr3_TRB"].astype(str).to_numpy(),
            "epi.aa": df["epitope"].astype(str).to_numpy(),
            "lab.binder": (df["binder"].to_numpy() if "binder" in df
                           else np.ones(len(df), int)),
        }).to_csv(path, index=False)

    def _index_map(self, tracked):
        import json
        from itertools import chain
        with open(os.path.join(self._emb_path(tracked), "index.json")) as f:
            idx = json.load(f)
        return set(chain(*idx.values()))

    def _datamodule(self, data_csv, tracked, batch_size=512, num_workers=0, shuffle=False):
        # shuffle for training (the CSV is label-sorted, so unshuffled batches are single-class and
        # collapse the score); keep it off only for order-preserving passes (eval, tracking).
        from utils.data import DataModule
        return DataModule.from_config({
            "data_path": data_csv, "embedding_path": self._emb_path(tracked),
            "embedding_keys": _EMB_KEYS, "concept_keys": [],
            "label_keys": ["lab.binder"], "mapping": _MAPPING,
            "batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers})

    def encode(self, df):
        return pd.DataFrame({"cdr3_TRA": df["cdr3_TRA"], "cdr3_TRB": df["cdr3_TRB"],
                             "epitope": df["epitope"]})

    # ------------------------------------------------------------------ embedding
    def _get_embedder(self, device="cpu"):
        emb = getattr(self, "_embedder", None)
        if emb is None or emb.device != device:
            from .esm_embed import ESMEmbedder
            self._embedder = ESMEmbedder(self.plm, device=device)
        return self._embedder

    def _embed_batch(self, df, device):
        """Embed the df's CDR3a/CDR3b/epitope on the fly, matching the store exactly."""
        emb = self._get_embedder(device)
        hsa, ama = emb.embed(df["cdr3_TRA"].astype(str).tolist())
        hsb, amb = emb.embed(df["cdr3_TRB"].astype(str).tolist())
        hse, ame = emb.embed(df["epitope"].astype(str).tolist())
        labels = torch.tensor(df["binder"].to_numpy() if "binder" in df
                              else np.ones(len(df), int))
        return {"hidden_states_a": hsa, "attention_mask_a": ama,
                "hidden_states_b": hsb, "attention_mask_b": amb,
                "hidden_states_e": hse, "attention_mask_e": ame, "labels": labels}

    # ------------------------------------------------------------------ build
    def build(self, seed=0, hidden_dim=320, **kwargs):
        seed_everything(seed)
        from utils.models import ModelLib
        return ModelLib[self.model_name].from_config(self.model_config,
                                                     hidden_dim=hidden_dim)

    # ------------------------------------------------------------------ valid rows
    def _valid_positions(self, df, tracked):
        """Row positions whose three sequences are all present in the embedding store."""
        store = self._index_map(tracked)
        pos = []
        for i in range(len(df)):
            a, b, e = (str(df["cdr3_TRA"].iloc[i]), str(df["cdr3_TRB"].iloc[i]),
                       str(df["epitope"].iloc[i]))
            if a in store and b in store and e in store:
                pos.append(i)
        return pos

    # ------------------------------------------------------------------ predict
    def predict(self, model, df, device="cpu", batch_size=256, **kwargs):
        batch = self._embed_batch(df, device)
        model = model.to(device).eval()
        n = len(df)
        scores = np.full(n, np.nan)
        with torch.no_grad():
            for s in range(0, n, batch_size):
                sub = {k: v[s:s + batch_size].to(device) for k, v in batch.items()}
                out = model(**sub)
                if isinstance(out, tuple):
                    out = out[0]
                scores[s:s + out.shape[0]] = out[:, 1].cpu().numpy()
        return scores

    # ------------------------------------------------------------------ attribute
    def attribute(self, model, method, df, device="cpu", batch_size=256, **kwargs):
        # every `tcrsrim_*` method (e.g. per-structure-source reg runs `tcrsrim_alphafold3`) is the
        # same by-design contact-map attribution; the name only labels the run directory.
        if not str(method).startswith("tcrsrim"):
            raise ValueError(f"{self.name} does not support {method!r}")
        batch = self._embed_batch(df, device)
        model = model.to(device).eval()
        n = len(df)
        out, cmaps = {}, {}
        with torch.no_grad():
            for s in range(0, n, batch_size):
                sub = {k: v[s:s + batch_size].to(device) for k, v in batch.items()}
                model(**sub)
                ae = model.ae_cap.contact_map.cpu().numpy()  # [B, La, Le]
                be = model.be_cap.contact_map.cpu().numpy()  # [B, Lb, Le]
                ma = sub["attention_mask_a"].cpu().numpy()
                mb = sub["attention_mask_b"].cpu().numpy()
                me = sub["attention_mask_e"].cpu().numpy()
                for bi in range(ae.shape[0]):
                    row = s + bi
                    na = max(int(ma[bi].sum()), 1)
                    nb = max(int(mb[bi].sum()), 1)
                    ne = max(int(me[bi].sum()), 1)
                    # average over the partner axis (the contact map is mask-zeroed)
                    a_imp = ae[bi].sum(axis=1) / ne
                    b_imp = be[bi].sum(axis=1) / ne
                    e_imp = (ae[bi].sum(axis=0) / na + be[bi].sum(axis=0) / nb) / 2
                    sa = str(df["cdr3_TRA"].iloc[row])
                    sb = str(df["cdr3_TRB"].iloc[row])
                    se = str(df["epitope"].iloc[row])
                    # residues live at positions 1..len (position 0 is the CLS token)
                    out[row] = normalise([
                        entry("peptide", se, e_imp[1:1 + len(se)]),
                        entry("CDR3a", sa, a_imp[1:1 + len(sa)]),
                        entry("CDR3b", sb, b_imp[1:1 + len(sb)])])
                    cmaps[row] = (
                        ae[bi, 1:1 + len(sa), 1:1 + len(se)].astype(np.float32),
                        be[bi, 1:1 + len(sb), 1:1 + len(se)].astype(np.float32))
        self._cmaps = cmaps
        self._cmap_sampleids = (df["sample_id"].to_numpy() if "sample_id" in df
                                else np.arange(len(df)))
        return out

    # ------------------------------------------------------------------ contact maps
    def record_extra(self, model, method, df, key, out_dir, device="cpu"):
        """Save the full predicted contact maps for every explanation sample."""
        if not self._cmaps:
            return
        payload = {}
        for row, (ae, be) in self._cmaps.items():
            sid = str(self._cmap_sampleids[row])
            payload[f"{sid}__ae"] = ae
            payload[f"{sid}__be"] = be
        np.savez_compressed(os.path.join(out_dir, f"{key}.npz"), **payload)

    # ------------------------------------------------------------------ features
    def features(self, model, df, region, device="cpu", **kwargs):
        """Per-residue ESM embeddings for a region (for clustering and InterPLM)."""
        col = {"CDR3a": "cdr3_TRA", "CDR3b": "cdr3_TRB", "peptide": "epitope"}[region]
        emb = self._get_embedder(device)
        hs, _ = emb.embed(df[col].astype(str).tolist())
        hs = hs.numpy()
        out = {}
        for row in range(len(df)):
            seq = str(df[col].iloc[row])
            out[row] = hs[row, 1:1 + len(seq)]  # skip CLS
        return out

    # ------------------------------------------------------------------ train
    def _build_reg_loader(self, reg_config):
        """Build the structure-regularization DataLoader from a contact-map JSON + embedding store."""
        from utils.data import DataModule, TCRXAIDataset

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        def _abs(p):
            return p if os.path.isabs(p) else os.path.join(root, p)

        regset = {
            "data_path": _abs(reg_config["json"]),
            "embedding_path": _abs(reg_config["embedding_path"]),
            "embedding_keys": ["tcr.a.cdr3.aa", "tcr.b.cdr3.aa", "epi.aa"],
            "concept_keys": [],
            "label_keys": ["lab.binder", "lab.cm.epi.cdr3a", "lab.cm.epi.cdr3b",
                           "lab.resolution"],
            "mapping": {
                "lab.binder": "labels",
                "tcr.a.cdr3.aa.hidden.states": "hidden_states_a",
                "tcr.a.cdr3.aa.attention.mask": "attention_mask_a",
                "tcr.b.cdr3.aa.hidden.states": "hidden_states_b",
                "tcr.b.cdr3.aa.attention.mask": "attention_mask_b",
                "epi.aa.hidden.states": "hidden_states_e",
                "epi.aa.attention.mask": "attention_mask_e",
                "lab.cm.epi.cdr3a": "labels_contact_map_ae",
                "lab.cm.epi.cdr3b": "labels_contact_map_be",
                "lab.resolution": "lab_resolution",
            },
            "batch_size": reg_config.get("batch_size", 16),
            "shuffle": True,
            "num_workers": reg_config.get("num_workers", 0),
        }
        return DataModule.from_config(regset, dataset_class=TCRXAIDataset).dataloader

    def train(self, train_csv, tracker=None, seed=0, epochs=1, track_every=1,
              batch_size=512, lr=1e-4, num_workers=4, layout=None, perf=True,
              test_csv=None, reg_config=None, **kwargs):
        import torch.optim as optim
        from utils.opts.f_epoch import forward_epoch

        seed_everything(seed)
        device = kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        # structure-reg strength lives in model_config (read by ContactAreaRegularizeClassifier),
        # so apply the requested regular_top_k before the model is built.
        if self.structure_reg and reg_config:
            self.model_config = {**self.model_config,
                                 "regular_top_k": reg_config.get(
                                     "regular_top_k",
                                     self.model_config.get("regular_top_k", 0.75))}
        dm = self._datamodule(train_csv, tracked=False, batch_size=batch_size,
                              num_workers=num_workers, shuffle=True)
        model = self.build(seed=seed, hidden_dim=dm.hidden_dim)
        model = model.to(device=device, dtype=dm.dtype)
        optimizer = optim.AdamW(model.parameters(), lr=lr)

        reg_loader = None
        if self.structure_reg and reg_config is not None:
            reg_loader = reg_config.get("dataloader")
            if reg_loader is None and reg_config.get("json"):
                reg_loader = self._build_reg_loader(reg_config)

        def checkpoint(key, epoch):
            acc = None
            if perf and test_csv:
                try:
                    acc = self._perf_step(model, key, epoch, tracker, layout, test_csv,
                                          device)
                except Exception as e:  # noqa: BLE001
                    print(f"  [perf] failed at {key}: {e!r}")
            if tracker is not None:
                tracker.step(model, key=key, accuracy=acc)
            if layout is not None:
                torch.save(model.state_dict(),
                           os.path.join(layout.checkpoints_dir(), f"{key}.pt"))

        checkpoint("init_0000", 0)  # untrained baseline
        for e in range(epochs):
            model.train()
            if reg_loader is not None:
                from utils.opts.train import regularize_model
                regularize_model(model, reg_loader, optimizer=optimizer, device=device,
                                 epoch=reg_config.get("epoch", 5), tqdm_bar=False)
            model.train()
            forward_epoch(model, dm.dataloader, device=device, optimizer=optimizer,
                          tqdm_bar=False, epoch=e)
            if e % track_every == 0 or e == epochs - 1:
                checkpoint(f"epoch_{e:04d}", e)
        if tracker is not None:
            tracker.close()
        return model

    def _perf_step(self, model, key, epoch, tracker, layout, test_csv, device):
        from ..eval import performance as P
        test_df = pd.read_csv(test_csv)
        common = pd.DataFrame({
            "cdr3_TRA": test_df["tcr.a.cdr3.aa"], "cdr3_TRB": test_df["tcr.b.cdr3.aa"],
            "epitope": test_df["epi.aa"], "binder": test_df["lab.binder"]})
        scores = self.predict(model, common, device=device)
        pred = pd.DataFrame({"peptide": common["epitope"], "label": common["binder"],
                             "score": scores}).dropna(subset=["score"])
        row = {"key": key, "epoch": epoch}
        macro = P.macro_row(pred)
        row.update({k: macro[k] for k in
                    ["roc_auc", "roc_auc_fpr01", "accuracy", "f1", "threshold"]})
        thr = macro["threshold"]
        acc = None
        if getattr(tracker, "track_set", "") == "tcrxai":
            tcr_scores = self.predict(model, tracker.track_df, device=device)
            acc = P.called_positive(tcr_scores, thr)
            row["acc_tcrxai"] = float(np.nanmean(acc))
            row["n_tcrxai"] = int(np.isfinite(acc).sum())
        if layout is not None:
            P.append_csv(layout.performance_csv(), row)
        return acc
