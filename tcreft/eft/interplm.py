"""Label residue-feature clusters, best-effort via InterPLM (Step 5)."""
from __future__ import annotations

import os
from collections import Counter

import numpy as np


def representative_motif(residues, top=3):
    """A short label from a cluster's residues: the most common amino acids."""
    residues = [r for r in residues if isinstance(r, str) and r]
    if not residues:
        return "?"
    counts = Counter(residues)
    common = "".join(a for a, _ in counts.most_common(top))
    return f"[{common}]"


def _annotate_residues(meta, sequences):
    """Fill each meta row's `residue` from the sample's region sequence, if available."""
    for m in meta:
        seq = sequences.get(m["sample"]) if sequences else None
        if seq is not None and 0 <= m["position"] < len(seq):
            m["residue"] = seq[m["position"]]
        else:
            m.setdefault("residue", "")
    return meta


# PLM name -> (InterPLM HF model, default layer). InterPLM publishes ReLU SAEs for these
# ESM-2 models on `Elana/InterPLM-{model}`; the default layer is the last one (matching the
# final hidden state the TCR-SRIM embeddings use). Other PLMs stay in motif-fallback mode.
INTERPLM_PLM_MAP = {
    "esm2_t6_8M_UR50D": ("esm2-8m", 6),
    "esm2_t33_650M_UR50D": ("esm2-650m", 33),
}


class InterPLMLabeler:
    """InterPLM SAE labeler. Downloads the released ReLU-SAE weights and reimplements the"""

    def __init__(self, cfg, plm="esm2_t6_8M_UR50D", layer=None):
        self.cfg = cfg
        self.plm = plm
        model_layer = INTERPLM_PLM_MAP.get(plm)
        self.hf_model = model_layer[0] if model_layer else None
        self.layer = layer if layer is not None else (model_layer[1] if model_layer
                                                       else None)
        self._enc_w = self._enc_b = self._bias = None
        self.dict_size = self.activation_dim = None
        self.normalize_to_sqrt_d = True  # the released weights are `ae_normalized.pt`
        self._try_load()

    def _try_load(self):
        """Download the released SAE weights for this PLM/layer; else stay in fallback."""
        if self.hf_model is None or self.layer is None:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=f"Elana/InterPLM-{self.hf_model}",
                                   filename=f"layer_{self.layer}/ae_normalized.pt")
            sd = torch.load(path, map_location="cpu", weights_only=True)
            self._enc_w = sd["encoder.weight"].float()      # [dict_size, d]
            self._enc_b = sd["encoder.bias"].float()        # [dict_size]
            self._bias = sd["bias"].float()                 # [d] pre-encoder bias
            self.dict_size, self.activation_dim = self._enc_w.shape
        except Exception as e:  # noqa: BLE001
            print(f"  [interplm] SAE load failed ({e!r}); using motif fallback",
                  flush=True)
            self._enc_w = None

    @property
    def available(self):
        return self._enc_w is not None

    def _embedder(self):
        emb = getattr(self, "_esm", None)
        if emb is None:
            from ..adaptors.esm_embed import ESMEmbedder
            self._esm = ESMEmbedder(self.plm, device="cpu")
        return self._esm

    def _sae_encode(self, X):
        """ReLU-SAE feature activations for rows of X, matching InterPLM's `ReLUSAE`."""
        import torch
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        if X.ndim == 1:
            X = X[None, :]
        if self.normalize_to_sqrt_d:
            d = X.shape[-1]
            X = torch.nn.functional.normalize(X, p=2, dim=-1) * (d ** 0.5)
        return torch.relu((X - self._bias) @ self._enc_w.T + self._enc_b)

    def feature_ids(self, centers, top_k=3):
        """Top SAE feature ids for each cluster center (only when the SAE is loaded)."""
        if not self.available:
            return None
        acts = self._sae_encode(centers)
        return [list(map(int, row.topk(min(top_k, row.numel())).indices.tolist()))
                for row in acts]

    def label_residues(self, sequences, residues_by_cluster, top_k=3):
        """Top SAE feature ids per cluster from the ESM embeddings of its residues."""
        if not self.available:
            return None
        uniq = sorted({str(s) for s in sequences.values() if s})
        if not uniq:
            return None
        hs, _ = self._embedder().embed(uniq)  # [U, L, H], CLS at position 0
        row = {s: i for i, s in enumerate(uniq)}
        out = {}
        for cid, residues in residues_by_cluster.items():
            vecs = []
            for sample, pos in residues:
                seq = str(sequences.get(sample, ""))
                if seq in row and 0 <= pos < len(seq):
                    vecs.append(hs[row[seq]][1 + pos].numpy())  # skip CLS
            if not vecs:
                out[cid] = None
                continue
            acts = self._sae_encode(np.vstack(vecs)).mean(0)
            out[cid] = list(map(int, acts.topk(min(top_k, acts.numel())).indices.tolist()))
        return out


def label_clusters(cluster_result, sequences=None, labeler=None):
    """Return `{cluster_id: {label, representative, interplm_features}}`."""
    meta = _annotate_residues(cluster_result.get("meta", []), sequences)
    if not meta:
        return {}
    clusters = sorted({m["cluster"] for m in meta if "cluster" in m})

    # Prefer InterPLM features from the ESM embeddings of each cluster's residues (works
    # without feature-space centers, so it fits the trajectory-clustering path). Fall back
    # to labeling the provided centers, then to a representative amino-acid motif.
    res_feats = None
    if labeler is not None and labeler.available and sequences:
        residues_by_cluster = {}
        for m in meta:
            if "cluster" in m:
                residues_by_cluster.setdefault(m["cluster"], []).append(
                    (m["sample"], m["position"]))
        res_feats = labeler.label_residues(sequences, residues_by_cluster)
    centers = cluster_result.get("centers")
    feat_ids = (labeler.feature_ids(centers) if labeler and labeler.available
                and res_feats is None and centers is not None and len(centers) else None)

    out = {}
    for cid in clusters:
        residues = [m.get("residue", "") for m in meta if m.get("cluster") == cid]
        motif = representative_motif(residues)
        ids = (res_feats.get(cid) if res_feats is not None
               else (feat_ids[cid] if feat_ids and cid < len(feat_ids) else None))
        label = f"InterPLM:{ids[0]}" if ids else motif
        out[cid] = {"label": label, "representative": motif,
                    "interplm_features": ids, "n_residues": len(residues)}
    return out
