"""PyTorch port of NetTCR-2.2's CNN_CDR123_global_max, plus BLOSUM50 encoding."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

KERNELS = [1, 3, 5, 7, 9]
N_FILTERS = 16
FEATURES = ["pep", "a1", "a2", "a3", "b1", "b2", "b3"]
MAX_LEN = {"pep": 12, "a1": 7, "a2": 8, "a3": 22, "b1": 6, "b2": 7, "b3": 23}
FEATURE_COL = {"pep": "peptide", "a1": "A1", "a2": "A2", "a3": "A3",
               "b1": "B1", "b2": "B2", "b3": "B3"}
FEATURE_REGION = {"pep": "peptide", "a1": "CDR1a", "a2": "CDR2a", "a3": "CDR3a",
                  "b1": "CDR1b", "b2": "CDR2b", "b3": "CDR3b"}
LENGTHS = [MAX_LEN[f] for f in FEATURES]
TOTAL_LEN = sum(LENGTHS)  # 85
EMBED_DIM = 20
NORM = 5.0

_BLOSUM = None


def _load_blosum():
    """Load blosum50_20aa from NetTCR's keras_utils (no TensorFlow import needed)."""
    global _BLOSUM
    if _BLOSUM is None:
        import keras_utils
        _BLOSUM = keras_utils.blosum50_20aa
    return _BLOSUM


def encode_series(seqs, max_len, encoding=None):
    """Right-pad with -1 rows, matching keras_utils.enc_list_bl_max_len, divided by 5."""
    if encoding is None:
        encoding = _load_blosum()
    out = np.full((len(seqs), max_len, 20), -1.0, dtype=np.float32)
    for i, s in enumerate(seqs):
        s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
        for j, aa in enumerate(s[:max_len]):
            if aa in encoding:
                out[i, j] = encoding[aa]
    return out / NORM


def encode_df(df, encoding=None):
    """Return the 7 encoded inputs in NetTCR's canonical order."""
    if encoding is None:
        encoding = _load_blosum()
    return [encode_series(df[FEATURE_COL[f]].values, MAX_LEN[f], encoding)
            for f in FEATURES]


def feature_slices():
    """(feature, start, end) offsets into the concatenated (85, 20) input."""
    out, off = [], 0
    for f, L in zip(FEATURES, LENGTHS):
        out.append((f, off, off + L))
        off += L
    return out


def concat_inputs(xs):
    return np.concatenate(xs, axis=1)


class SamePadConv1d(nn.Module):
    """Conv1d with Keras 'same' padding (asymmetric for even kernel sizes)."""

    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(in_ch, out_ch, k)
        total = k - 1
        self.pad = (total // 2, total - total // 2)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, self.pad))


class NetTCRTorch(nn.Module):
    """Single-input PyTorch NetTCR-2.2. Input (B, 85, 20), output (B, 1) sigmoid."""

    def __init__(self, dropout_rate=0.6):
        super().__init__()
        self.slices = feature_slices()
        self.convs = nn.ModuleDict()
        for f in FEATURES:
            for k in KERNELS:
                self.convs[f"{f}_{k}"] = SamePadConv1d(EMBED_DIM, N_FILTERS, k)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(len(FEATURES) * len(KERNELS) * N_FILTERS, 64)
        self.out = nn.Linear(64, 1)
        self.activations = {}

    def branch_maps(self, x):
        maps = {}
        for f, s, e in self.slices:
            seg = x[:, s:e, :].transpose(1, 2)
            for k in KERNELS:
                maps[f"{f}_{k}"] = self.relu(self.convs[f"{f}_{k}"](seg))
        return maps

    def forward(self, x):
        maps = self.branch_maps(x)
        self.activations = maps
        pooled = [maps[f"{f}_{k}"].max(dim=2).values for f in FEATURES for k in KERNELS]
        cat = torch.cat(pooled, dim=1)
        h = torch.sigmoid(self.dense(self.dropout(cat)))
        return torch.sigmoid(self.out(h))


def load_keras_model(h5_path):
    """Load a Keras NetTCR checkpoint, registering its custom auc_01 metric."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.metrics import roc_auc_score

    def _np_auc(y_true, y_pred):
        try:
            return roc_auc_score(y_true, y_pred, max_fpr=0.1)
        except ValueError:
            return np.array([float(0)])

    def auc_01(y_true, y_pred):
        return tf.numpy_function(_np_auc, [y_true, y_pred], tf.float64)

    return keras.models.load_model(h5_path, custom_objects={"auc_01": auc_01})


def _conv_by_key(kmodel):
    conv, dense = [], []
    for layer in kmodel.layers:
        cls = layer.__class__.__name__
        if cls == "Conv1D":
            conv.append(layer)
        elif cls == "Dense":
            dense.append(layer)
    by_key = {}
    for layer in conv:
        inbound = layer.input.name.split("/")[0].split(":")[0]
        by_key[(inbound, int(layer.kernel_size[0]))] = layer
    return by_key, dense


def copy_keras_into_torch(kmodel, tmodel):
    """Transfer Keras weights into the PyTorch port (Keras kernel (k,in,out) to torch)."""
    by_key, dense = _conv_by_key(kmodel)
    with torch.no_grad():
        for f in FEATURES:
            for k in KERNELS:
                W, b = by_key[(f, k)].get_weights()
                c = tmodel.convs[f"{f}_{k}"].conv
                c.weight.copy_(torch.from_numpy(W.transpose(2, 1, 0).copy()))
                c.bias.copy_(torch.from_numpy(b.copy()))
        if len(dense) != 2:
            raise ValueError(f"expected 2 Dense layers, found {len(dense)}")
        for kl, tl in zip(dense, [tmodel.dense, tmodel.out]):
            W, b = kl.get_weights()
            tl.weight.copy_(torch.from_numpy(W.T.copy()))
            tl.bias.copy_(torch.from_numpy(b.copy()))
    return tmodel


def from_keras(h5_path, dropout_rate=0.6):
    kmodel = load_keras_model(h5_path)
    tmodel = NetTCRTorch(dropout_rate=dropout_rate)
    copy_keras_into_torch(kmodel, tmodel)
    return tmodel, kmodel


def keras_predict(kmodel, df, batch_size=4096):
    xs = encode_df(df)
    feed = {f: xs[i] for i, f in enumerate(FEATURES)}
    return kmodel.predict(feed, verbose=0, batch_size=batch_size).flatten()


def verify_keras_torch(kmodel, tmodel, df, atol=1e-4, n=256):
    """Return max abs diff between Keras and the port on `df`; raise if it exceeds atol."""
    df = df.head(n)
    xs = encode_df(df)
    kp = kmodel.predict({f: xs[i] for i, f in enumerate(FEATURES)}, verbose=0).flatten()
    tmodel.eval()
    with torch.no_grad():
        tp = tmodel(torch.from_numpy(concat_inputs(xs))).numpy().flatten()
    diff = float(np.max(np.abs(kp - tp)))
    if not diff < atol:
        raise AssertionError(f"PyTorch port diverges from Keras: {diff:.3e} >= {atol:.1e}")
    return diff


class _BranchWrapper(nn.Module):
    """Expose one CDR/peptide branch as the input of an otherwise fixed model."""

    def __init__(self, model, full_x, start, end):
        super().__init__()
        self.model = model
        self.register_buffer("full_x", full_x)
        self.start, self.end = start, end

    def forward(self, x):
        seg = x.squeeze(-1).transpose(1, 2)
        full = self.full_x.clone()
        full[:, self.start:self.end, :] = seg
        return self.model(full)


def gradcam_entries(tmodel, nett_df, device="cpu"):
    """Grad-CAM over the port's conv branches; returns {row_index -> [entry]}."""
    from pytorch_grad_cam import GradCAM

    from ..interps.base import entry, normalise

    tmodel = tmodel.to(device).eval()
    xs = encode_df(nett_df)
    full_x = torch.from_numpy(concat_inputs(xs)).to(device)
    slices = {f: (s, e) for f, s, e in feature_slices()}

    class _BinaryTarget:
        def __call__(self, out):
            return out[0]

    def _reshape(t):
        return t.unsqueeze(-1)

    cams = {}
    for feat in FEATURES:
        s, e = slices[feat]
        wrapper = _BranchWrapper(tmodel, full_x, s, e).to(device).eval()
        target_layers = [tmodel.convs[f"{feat}_{k}"].conv for k in KERNELS]
        branch_in = full_x[:, s:e, :].transpose(1, 2).unsqueeze(-1).contiguous()
        with GradCAM(model=wrapper, target_layers=target_layers,
                     reshape_transform=_reshape) as cam:
            g = cam(input_tensor=branch_in,
                    targets=[_BinaryTarget() for _ in range(len(nett_df))])
        cams[feat] = np.asarray(g).reshape(len(nett_df), -1)

    out = {}
    for i in range(len(nett_df)):
        entries = [entry(FEATURE_REGION[f], nett_df[FEATURE_COL[f]].iloc[i], cams[f][i])
                   for f in FEATURES]
        out[i] = normalise(entries)
    return out
