"""NetTCR-2.2 adaptor."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from ..interps.base import entry, normalise
from ..utils.paths import register_model_paths
from ..utils.seeding import seed_everything
from . import nettcr_port as port
from .base import ModelAdaptor


def _trim_cdr3(series):
    """NetTCR uses trimmed CDR3 (no leading C / trailing F)."""
    return (series.astype(str).str.replace(r"^C", "", regex=True)
            .str.replace(r"F$", "", regex=True))


class NetTCRAdaptor(ModelAdaptor):
    name = "nettcr2.2"
    supported_methods = ["nettcr2.2_gradcam"]

    def __init__(self, cfg, dropout_rate=0.6, **kwargs):
        super().__init__(cfg, **kwargs)
        self.dropout_rate = dropout_rate
        register_model_paths(cfg, ["nettcr2.2"])
        self.root = cfg.path("models", "nettcr2.2")
        self._verified = False

    # ------------------------------------------------------------------ build
    def build(self, seed=0, **kwargs):
        seed_everything(seed)
        import tensorflow as tf
        import random
        np.random.seed(seed)
        random.seed(seed)
        tf.random.set_seed(seed)
        from nettcr_archs import CNN_CDR123_global_max
        return CNN_CDR123_global_max(self.dropout_rate, seed)

    # ------------------------------------------------------------------ encode
    def _nettcr_frame(self, df):
        return pd.DataFrame({
            "peptide": df["epitope"].to_numpy(),
            "A1": df["CDR1a"].to_numpy() if "CDR1a" in df else "",
            "A2": df["CDR2a"].to_numpy() if "CDR2a" in df else "",
            "A3": _trim_cdr3(df["cdr3_TRA"]).to_numpy(),
            "B1": df["CDR1b"].to_numpy() if "CDR1b" in df else "",
            "B2": df["CDR2b"].to_numpy() if "CDR2b" in df else "",
            "B3": _trim_cdr3(df["cdr3_TRB"]).to_numpy(),
            "binder": df["binder"].to_numpy() if "binder" in df else np.zeros(len(df), int),
        })

    def encode(self, df):
        return self._nettcr_frame(df)

    # ------------------------------------------------------------------ predict
    def predict(self, model, df, device="cpu", **kwargs):
        return port.keras_predict(model, self._nettcr_frame(df))

    # ------------------------------------------------------------------ attribute
    def _port(self, kmodel, verify_df=None):
        tmodel = port.NetTCRTorch(dropout_rate=0.0)
        port.copy_keras_into_torch(kmodel, tmodel)
        tmodel.eval()
        if not self._verified and verify_df is not None:
            diff = port.verify_keras_torch(kmodel, tmodel, verify_df)
            print(f"  [gate] NetTCR port matches Keras to {diff:.2e}", flush=True)
            self._verified = True
        return tmodel

    def attribute(self, model, method, df, device="cpu", **kwargs):
        if method != "nettcr2.2_gradcam":
            raise ValueError(f"{self.name} does not support {method!r}")
        nett = self._nettcr_frame(df)
        tmodel = self._port(model, verify_df=nett)
        return port.gradcam_entries(tmodel, nett, device=device)

    # ------------------------------------------------------------------ features
    def features(self, model, df, region, device="cpu", **kwargs):
        """Per-residue conv-branch activations for a region (concatenated over kernels)."""
        import torch
        nett = self._nettcr_frame(df)
        tmodel = self._port(model, verify_df=nett)
        feat_key = {v: k for k, v in port.FEATURE_REGION.items()}[region]
        s, e = {f: (s, e) for f, s, e in port.feature_slices()}[feat_key]
        xs = port.encode_df(nett)
        full_x = torch.from_numpy(port.concat_inputs(xs))
        out = {}
        with torch.no_grad():
            maps = tmodel.branch_maps(full_x)  # {feat_kernel: [B, 16, L]}
            stacked = np.concatenate(
                [maps[f"{feat_key}_{k}"].cpu().numpy() for k in port.KERNELS], axis=1)
            # [B, 16*5, L] -> per residue feature vector [L, 80]
            for i in range(len(nett)):
                seq = str(nett[port.FEATURE_COL[feat_key]].iloc[i])
                out[i] = stacked[i].T[:len(seq)]
        return out

    # ------------------------------------------------------------------ train
    def train(self, train_csv, val_csv=None, tracker=None, seed=0, epochs=1,
              track_every=1, batch_size=64, lr=0.001, patience=100, layout=None,
              perf=True, test_csv=None, **kwargs):
        import random

        import tensorflow as tf
        from tensorflow import keras

        seed_everything(seed)
        np.random.seed(seed)
        random.seed(seed)
        tf.random.set_seed(seed)
        from nettcr_archs import CNN_CDR123_global_max

        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv) if val_csv else train_df
        enc = port._load_blosum()

        # Peptide-frequency sample weighting, exactly as the published pan trainer.
        vc = train_df.peptide.value_counts()
        wd = np.log2(train_df.shape[0] / vc) / np.log2(len(train_df.peptide.unique()))
        wd = wd * (train_df.shape[0] / np.sum(wd * vc))
        w_train = train_df["peptide"].map(wd).to_numpy()
        w_val = val_df["peptide"].map(wd).fillna(1.0).to_numpy()

        def feed(df):
            xs = port.encode_df(df)  # df already in NetTCR columns (peptide, A1..B3)
            return {f: xs[i] for i, f in enumerate(port.FEATURES)}

        x_train, x_val = feed(train_df), feed(val_df)

        def _np_auc(y_true, y_pred):
            from sklearn.metrics import roc_auc_score
            try:
                return roc_auc_score(y_true, y_pred, max_fpr=0.1)
            except ValueError:
                return np.array([float(0)])

        def auc_01(y_true, y_pred):
            return tf.numpy_function(_np_auc, [y_true, y_pred], tf.float64)

        model = CNN_CDR123_global_max(self.dropout_rate, seed)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                      loss=keras.losses.BinaryCrossentropy(),
                      metrics=[auc_01, "AUC"], weighted_metrics=[])

        callbacks = []
        if tracker is not None:
            callbacks.append(self._callback(tracker, track_every, layout, test_csv, perf))
        model.fit(x=x_train, y=train_df["binder"].to_numpy(), batch_size=batch_size,
                  epochs=epochs, verbose=2, sample_weight=w_train,
                  validation_data=(x_val, val_df["binder"].to_numpy(), w_val),
                  validation_batch_size=batch_size, shuffle=True, callbacks=callbacks)
        return model

    def _callback(self, tracker, every, layout, test_csv, perf):
        from tensorflow import keras
        adaptor = self

        class _Cb(keras.callbacks.Callback):
            def _step(self, key, epoch):
                acc = None
                if perf and test_csv:
                    try:
                        acc = adaptor._perf_step(self.model, key, epoch, tracker,
                                                 layout, test_csv)
                    except Exception as e:  # noqa: BLE001
                        print(f"  [perf] failed at {key}: {e!r}", file=sys.stderr)
                score = adaptor.predict(self.model, tracker.track_df)
                tracker.step(self.model, key=key, accuracy=acc, score=score)
                if layout is not None:
                    try:
                        self.model.save(os.path.join(layout.checkpoints_dir(),
                                                     f"{key}.h5"))
                    except Exception:  # noqa: BLE001
                        pass

            def on_train_begin(self, logs=None):
                self._step("init_0000", 0)

            def on_epoch_end(self, epoch, logs=None):
                if epoch % every:
                    return
                self._step(f"epoch_{epoch:04d}", epoch)

            def on_train_end(self, logs=None):
                tracker.close()

        return _Cb()

    def _perf_step(self, model, key, epoch, tracker, layout, test_csv):
        from ..eval import performance as P
        # The NetTCR test CSV is already in NetTCR columns (peptide, A1..B3, binder), so
        # it is scored directly rather than round-tripped through the common schema (which
        # would re-trim an already-trimmed CDR3).
        test_df = pd.read_csv(test_csv)
        scores = port.keras_predict(model, test_df)
        pred = pd.DataFrame({"peptide": test_df["peptide"], "label": test_df["binder"],
                             "score": scores}).dropna(subset=["score"])
        row = {"key": key, "epoch": epoch}
        macro = P.macro_row(pred)
        row.update({k: macro[k] for k in
                    ["roc_auc", "roc_auc_fpr01", "accuracy", "f1", "threshold"]})
        thr = macro["threshold"]
        acc = None
        if getattr(tracker, "track_set", "") == "tcrxai":
            tcr_scores = self.predict(model, tracker.track_df)
            acc = P.called_positive(tcr_scores, thr)
            row["acc_tcrxai"] = float(np.nanmean(acc))
            row["n_tcrxai"] = int(np.isfinite(acc).sum())
        if layout is not None:
            P.append_csv(layout.performance_csv(), row)
        return acc
