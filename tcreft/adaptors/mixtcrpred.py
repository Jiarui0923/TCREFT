"""MixTCRpred adaptor."""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import pandas as pd
import torch

from ..interps import attnlrp, gradcam
from ..interps.base import entry, normalise
from ..utils.paths import register_model_paths
from ..utils.seeding import seed_everything
from .base import ModelAdaptor

# Block token layout for padding [epitope 15, cdr3a 20, cdr3b 20, cdr12 10].
_BLOCK_REGIONS = {
    "TRA": [("CDR1a", 0, 10), ("CDR2a", 10, 20), ("CDR3a", 20, 40)],
    "TRB": [("CDR1b", 0, 10), ("CDR2b", 10, 20), ("CDR3b", 20, 40)],
    "epi": [("peptide", 0, 15)],
}
_REGION_ORDER = ["peptide", "CDR1a", "CDR2a", "CDR3a", "CDR1b", "CDR2b", "CDR3b"]


class MixTCRpredAdaptor(ModelAdaptor):
    name = "mixtcrpred"
    supported_methods = ["mixtcrpred_attnlrp", "mixtcrpred_gradcam"]
    PADDING = [15, 20, 20, 10]  # epitope, cdr3a, cdr3b, cdr12

    def __init__(self, cfg, variant="with_epi", **kwargs):
        super().__init__(cfg, **kwargs)
        self.variant = variant
        register_model_paths(cfg, ["mixtcrpred"])
        self.root = cfg.path("models", "mixtcrpred")

    # ------------------------------------------------------------------ helpers
    def _config_ini(self):
        return os.path.join(self.root, "src", "config.ini")

    def _tm(self):
        import MixTCRpred_training_module as tm
        return tm

    # ------------------------------------------------------------------ build
    def build(self, seed=0, **kwargs):
        seed_everything(seed)
        import pytorch_lightning as pl
        pl.seed_everything(seed, workers=True)
        tm = self._tm()
        cfg_ini = tm.load_config(self._config_ini())
        return tm.build_model(cfg_ini, self.PADDING, self.variant)

    # ------------------------------------------------------------------ encode
    def _mix_frame(self, df):
        """Common-schema frame to MixTCRpred's input frame."""
        n = len(df)
        return pd.DataFrame({
            "epitope": df["epitope"].to_numpy(),
            "cdr3_TRA": df["cdr3_TRA"].to_numpy(), "cdr3_TRB": df["cdr3_TRB"].to_numpy(),
            "TRAV": df["TRAV"].to_numpy() if "TRAV" in df else np.full(n, np.nan),
            "TRAJ": df["TRAJ"].to_numpy() if "TRAJ" in df else np.full(n, np.nan),
            "TRBV": df["TRBV"].to_numpy() if "TRBV" in df else np.full(n, np.nan),
            "TRBJ": df["TRBJ"].to_numpy() if "TRBJ" in df else np.full(n, np.nan),
            "tp": df["binder"].to_numpy() if "binder" in df else np.zeros(n, int),
        })

    def encode(self, df):
        return self._mix_frame(df)

    def _cdr12(self, df):
        """Direct CDR1/2 when the tracked set has no V genes (for example TCR-XAI)."""
        if "TRAV" in df and pd.Series(df["TRAV"]).notna().any():
            return None
        need = ["CDR1a", "CDR2a", "CDR1b", "CDR2b"]
        if not all(c in df.columns for c in need):
            return None
        return {i: tuple(df[c].iloc[i] for c in need) for i in range(len(df))}

    def _dataset(self, df):
        from src.dataloaders import db_transformer
        mix = self._mix_frame(df).reset_index(drop=True)
        ds = db_transformer(mix.copy(), padding=self.PADDING, istrain=False,
                            host="HomoSapiens")
        cdr12 = self._cdr12(df)
        if cdr12 is not None:
            _inject_cdr12(ds, cdr12)
        return ds

    def _sequences(self, ds):
        """The exact strings MixTCRpred embedded, including its CDR1/CDR2."""
        seqs = []
        for i in range(ds.len):
            trav, trbv = ds.TRAV[i], ds.TRBV[i]
            trav = trav if isinstance(trav, str) else ""
            trbv = trbv if isinstance(trbv, str) else ""
            if trav and "*" not in trav:
                trav += "*01"
            if trbv and "*" not in trbv:
                trbv += "*01"
            epi, a3, b3 = ds.seq[i][0], ds.seq[i][1], ds.seq[i][2]
            seqs.append({
                "peptide": epi, "CDR3a": a3, "CDR3b": b3,
                "CDR1a": ds.map_va_cdr1.get(trav, ""),
                "CDR2a": ds.map_va_cdr2.get(trav, ""),
                "CDR1b": ds.map_vb_cdr1.get(trbv, ""),
                "CDR2b": ds.map_vb_cdr2.get(trbv, ""),
            })
        return seqs

    # ------------------------------------------------------------------ predict
    def predict(self, model, df, device="cpu", batch_size=256):
        ds = self._dataset(df)
        kept = ds.data.index.tolist()
        dev = next(model.parameters()).device
        was_training = model.training
        model.eval()
        out = []
        try:
            with torch.no_grad():
                for start in range(0, ds.len, batch_size):
                    items = [ds[j] for j in range(start, min(start + batch_size, ds.len))]
                    inp = [torch.stack([x[1][k] for x in items]).to(dev)
                           for k in range(7)]
                    logits = model(inp, mask=True)
                    out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        finally:
            if was_training:
                model.train()
        scores = np.concatenate(out) if out else np.zeros(0)
        aligned = np.full(len(df), np.nan)
        aligned[np.asarray(kept, dtype=int)] = scores
        return aligned

    # ------------------------------------------------------------------ attribute
    def _blocks_to_entries(self, tra, trb, epi, seq):
        region_arr = {}
        for name, s, e in _BLOCK_REGIONS["TRA"]:
            region_arr[name] = tra[s:e]
        for name, s, e in _BLOCK_REGIONS["TRB"]:
            region_arr[name] = trb[s:e]
        for name, s, e in _BLOCK_REGIONS["epi"]:
            region_arr[name] = epi[s:e]
        return normalise([entry(name, seq[name], region_arr[name])
                          for name in _REGION_ORDER])

    def attribute(self, model, method, df, device="cpu", batch_size=16, **kwargs):
        if method not in self.supported_methods:
            raise ValueError(f"{self.name} does not support {method!r}")
        ds = self._dataset(df)
        seqs = self._sequences(ds)
        kept = ds.data.index.tolist()
        dev = next(model.parameters()).device
        was_training = model.training

        attnlrp.disable_inplace(model)
        undo = attnlrp.patch_mixtcrpred_attention() if method == "mixtcrpred_attnlrp" \
            else None
        model.eval()
        rel_by_pos = {}
        try:
            for start in range(0, ds.len, batch_size):
                items = [ds[j] for j in range(start, min(start + batch_size, ds.len))]
                inp = [torch.stack([it[1][k] for it in items]).to(dev) for k in range(7)]
                if method == "mixtcrpred_attnlrp":
                    rel, _ = attnlrp.mixtcrpred_relevance(model, inp, target_class=1)
                else:
                    rel, _ = gradcam.mixtcrpred_cam(model, inp, target_class=1)
                tra, trb, epi = (r.cpu().numpy() for r in rel)
                for bi in range(len(items)):
                    rel_by_pos[start + bi] = (tra[bi], trb[bi], epi[bi])
        finally:
            if undo is not None:
                undo()
            if was_training:
                model.train()

        out = {}
        for pos, orig in enumerate(kept):
            if pos not in rel_by_pos:
                continue
            tra, trb, epi = rel_by_pos[pos]
            out[orig] = self._blocks_to_entries(tra, trb, epi, seqs[pos])
        return out

    # ------------------------------------------------------------------ features
    def features(self, model, df, region, device="cpu", **kwargs):
        """Per-residue token-embedding features for a region, for clustering (Step 5)."""
        ds = self._dataset(df)
        seqs = self._sequences(ds)
        kept = ds.data.index.tolist()
        dev = next(model.parameters()).device
        emb = model.embedding_tok
        block, sl = _region_block(region)
        feats = {}
        model.eval()
        with torch.no_grad():
            for pos in range(ds.len):
                inp = [t.unsqueeze(0).to(dev) for t in ds[pos][1]]
                # embed the tokens of the requested block directly
                idx = {"TRA": torch.cat([inp[3], inp[4], inp[1]], 1),
                       "TRB": torch.cat([inp[5], inp[6], inp[2]], 1),
                       "epi": inp[0]}[block]
                e = emb(idx)[0].cpu().numpy()  # [tokens, dim]
                s, t = sl
                feats[kept[pos]] = e[s:t][:len(seqs[pos][region])]
        return feats

    # ------------------------------------------------------------------ train
    def train(self, train_csv, test_csv=None, tracker=None, seed=0, epochs=1,
              track_every=1, gpus=None, batch_size=64, num_workers=1, epitope=None,
              layout=None, perf=True, **kwargs):
        import pytorch_lightning as pl
        seed_everything(seed)
        pl.seed_everything(seed, workers=True)
        tm = self._tm()
        cfg_ini = tm.load_config(self._config_ini())
        args = types.SimpleNamespace(
            train=train_csv, test=test_csv, variant=self.variant,
            padding=self.PADDING, batch_size=batch_size, num_workers=num_workers,
            seed=seed, epitope=epitope, host="HomoSapiens")
        datamodule = tm.build_datamodule(args)
        model = tm.build_model(cfg_ini, self.PADDING, self.variant)

        callbacks = []
        if tracker is not None:
            callbacks.append(self._callback(tracker, track_every, layout, test_csv, perf))
        ckpt_dir = layout.checkpoints_dir() if layout else "./model_checkpoints"
        trainer, _mc = tm.build_trainer(gpus, ckpt_dir, epochs, callbacks)
        trainer.fit(model, datamodule=datamodule)
        return model

    def _callback(self, tracker, every, layout, test_csv, perf):
        import pytorch_lightning as pl
        adaptor = self

        class _Cb(pl.Callback):
            def _step(self, trainer, module, tag):
                epoch = int(trainer.current_epoch)
                if tag == "epoch" and epoch % every:
                    return
                key = f"{tag}_{epoch:04d}"
                acc = None
                if perf and test_csv:
                    try:
                        acc = adaptor._perf_step(module, key, epoch, tracker,
                                                 layout, test_csv)
                    except Exception as e:  # noqa: BLE001
                        print(f"  [perf] failed at {key}: {e!r}", file=sys.stderr)
                tracker.step(module, key=key, accuracy=acc)
                if layout is not None:
                    try:
                        trainer.save_checkpoint(
                            os.path.join(layout.checkpoints_dir(), f"{key}.ckpt"))
                    except Exception:  # noqa: BLE001
                        pass

            def on_train_start(self, trainer, module):
                self._step(trainer, module, "init")

            def on_train_epoch_end(self, trainer, module):
                self._step(trainer, module, "epoch")

            def on_train_end(self, trainer, module):
                tracker.close()

        return _Cb()

    def _perf_step(self, model, key, epoch, tracker, layout, test_csv):
        """Score the held-out set and the tracked TCR-XAI set; write performance.csv."""
        from ..eval import performance as P
        test_df = pd.read_csv(test_csv)
        common = _mix_test_to_common(test_df)
        scores = self.predict(model, common)
        pred = pd.DataFrame({"peptide": common["epitope"], "label": common["binder"],
                             "score": scores}).dropna(subset=["score"])
        row = {"key": key, "epoch": epoch}
        macro = P.macro_row(pred)
        row.update({f"{k}": macro[k] for k in
                    ["roc_auc", "roc_auc_fpr01", "accuracy", "f1", "threshold"]})
        thr = macro["threshold"]
        # TCR-XAI accuracy at the inherited threshold
        acc = None
        if getattr(tracker, "track_set", "") == "tcrxai":
            tcr_scores = self.predict(model, tracker.track_df)
            acc = P.called_positive(tcr_scores, thr)
            row["acc_tcrxai"] = float(np.nanmean(acc))
            row["n_tcrxai"] = int(np.isfinite(acc).sum())
        if layout is not None:
            P.append_csv(layout.performance_csv(), row)
        return acc


def _region_block(region):
    for block, regs in _BLOCK_REGIONS.items():
        for name, s, e in regs:
            if name == region:
                return block, (s, e)
    raise ValueError(f"MixTCRpred does not consume region {region!r}")


def _mix_test_to_common(df):
    """Map a MixTCRpred-format test CSV (epitope/cdr3_TRA/.../tp) to the common schema."""
    out = pd.DataFrame({
        "epitope": df.get("epitope"), "cdr3_TRA": df.get("cdr3_TRA"),
        "cdr3_TRB": df.get("cdr3_TRB"),
        "TRAV": df.get("TRAV"), "TRAJ": df.get("TRAJ"),
        "TRBV": df.get("TRBV"), "TRBJ": df.get("TRBJ"),
        "binder": df["tp"] if "tp" in df else df.get("binder", 0),
    })
    return out


def _inject_cdr12(ds, cdr12):
    """Supply CDR1/CDR2 directly instead of deriving them from a V gene."""
    ds.map_va_cdr1 = dict(ds.map_va_cdr1)
    ds.map_va_cdr2 = dict(ds.map_va_cdr2)
    ds.map_vb_cdr1 = dict(ds.map_vb_cdr1)
    ds.map_vb_cdr2 = dict(ds.map_vb_cdr2)
    limit = ds.padding[-1]
    for pos, orig in enumerate(ds.data.index.tolist()):
        vals = cdr12.get(orig)
        if not vals:
            continue
        a1, a2, b1, b2 = (str(v)[:limit] for v in vals)
        ka, kb = f"__TCRXAI_A{pos}__*01", f"__TCRXAI_B{pos}__*01"
        ds.TRAV[pos] = ka
        ds.TRBV[pos] = kb
        ds.map_va_cdr1[ka] = str(a1)
        ds.map_va_cdr2[ka] = str(a2)
        ds.map_vb_cdr1[kb] = str(b1)
        ds.map_vb_cdr2[kb] = str(b2)
