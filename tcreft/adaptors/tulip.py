"""TULIP adaptor."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

from ..interps.base import entry, normalise
from ..utils.paths import register_model_paths
from ..utils.seeding import seed_everything
from .base import ModelAdaptor

_QCAI_CFG = dict(num_attn_heads=1, num_hidden_layers=2, hidden_size=128)


class TulipAdaptor(ModelAdaptor):
    name = "tulip"

    def __init__(self, cfg, nomhc=False, modelconfig=None, **kwargs):
        super().__init__(cfg, **kwargs)
        register_model_paths(cfg, ["tulip", "qcai"])
        self.tulip_root = cfg.path("models", "tulip")
        self.qcai_root = cfg.path("models", "qcai")
        self.nomhc = nomhc
        self.modelconfig = modelconfig or os.path.join(
            self.tulip_root, "configs", "shallow0_decoupled.config.json")
        self.supported_methods = (["tulip_qcai_nomhc"] if nomhc
                                  else ["tulip_qcai_mhc", "tulip_attnlrp_mhc"])
        self._qcai = None

    # ------------------------------------------------------------------ tokenizers/build
    def _build_tokenizers(self):
        from transformers import AutoTokenizer
        from tokenizers.processors import TemplateProcessing
        tok = AutoTokenizer.from_pretrained(os.path.join(self.tulip_root, "aatok/"))
        for name, val in [("pad_token", "<PAD>"), ("sep_token", "<MIS>"),
                          ("cls_token", "<CLS>"), ("eos_token", "<EOS>"),
                          ("mask_token", "<MASK>")]:
            if getattr(tok, name) is None:
                tok.add_special_tokens({name: val})
        tok._tokenizer.post_processor = TemplateProcessing(
            single="<CLS> $A <EOS>", pair="<CLS> $A <MIS> $B:1 <EOS>:1",
            special_tokens=[("<EOS>", 2), ("<CLS>", 3), ("<MIS>", 4)])
        sub = "nomhctok/" if self.nomhc else "mhctok/"
        mhctok = AutoTokenizer.from_pretrained(os.path.join(self.tulip_root, sub))
        return tok, mhctok

    def _build_model(self, tok, mhctok):
        import json
        from transformers import BertConfig, BertModel
        from src.multiTrans import BertLastPooler, Tulip, TulipPetal
        with open(self.modelconfig) as fh:
            mc = json.load(fh)
        vocab = len(tok._tokenizer.get_vocab())
        mhcvocab = len(mhctok._tokenizer.get_vocab())

        def enc(h, l):
            c = BertConfig(vocab_size=vocab, max_position_embeddings=50,
                           num_attention_heads=h, num_hidden_layers=l,
                           hidden_size=mc["hidden_size"], type_vocab_size=1,
                           pad_token_id=tok.pad_token_id)
            c.mhc_vocab_size = mhcvocab
            return c

        def dec(h, l):
            c = BertConfig(vocab_size=vocab, max_position_embeddings=50,
                           num_attention_heads=h, num_hidden_layers=l,
                           hidden_size=mc["hidden_size"], type_vocab_size=1,
                           is_decoder=True, pad_token_id=tok.pad_token_id)
            c.add_cross_attention = True
            return c

        eA = BertModel(enc(mc["num_attn_heads_encoder_cdr"], mc["num_hidden_layers_encoder_cdr"]))
        eB = BertModel(enc(mc["num_attn_heads_encoder_cdr"], mc["num_hidden_layers_encoder_cdr"]))
        eE = BertModel(enc(mc["num_attn_heads_encoder_pep"], mc["num_hidden_layers_encoder_pep"]))
        dA = TulipPetal(dec(mc["num_attn_heads_decoder_cdr"], mc["num_hidden_layers_decoder_cdr"]))
        dB = TulipPetal(dec(mc["num_attn_heads_decoder_cdr"], mc["num_hidden_layers_decoder_cdr"]))
        dE = TulipPetal(dec(mc["num_attn_heads_decoder_pep"], mc["num_hidden_layers_decoder_pep"]))
        dA.pooler = BertLastPooler(config=dec(1, 2))
        dB.pooler = BertLastPooler(config=dec(1, 2))
        dE.pooler = BertLastPooler(config=dec(1, 2))
        model = Tulip(encoderA=eA, encoderB=eB, encoderE=eE,
                      decoderA=dA, decoderB=dB, decoderE=dE)
        model.skipMiss = False
        return model

    def build(self, seed=0, **kwargs):
        import torch.nn as nn
        seed_everything(seed)
        tok, mhctok = self._build_tokenizers()
        model = self._build_model(tok, mhctok)
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
        return model

    # ------------------------------------------------------------------ common inputs
    def encode(self, df):
        return self._tulip_frame(df)

    def _tulip_frame(self, df):
        """Common-schema frame to TULIP's CDR3a/CDR3b/peptide/MHC/binder columns."""
        _, mhctok = self._build_tokenizers()
        vocab = set(mhctok.get_vocab().keys())

        def seq(col):
            v = df[col].astype("object").where(df[col].notna(), "<MIS>")
            return v.astype(str).str.strip().replace({"": "<MIS>", "nan": "<MIS>"})

        mhc = df["MHC"].astype(str).str.strip()
        missing = mhc.isin(["nan", "None", ""]) | df["MHC"].isna()
        head = mhc[~missing]
        if len(head) and not head.iloc[0].startswith(("HLA", "H2", "H-2", "I-")):
            mhc = mhc.mask(~missing, "HLA-" + mhc)
        unknown = ~mhc.isin(vocab) | missing
        mhc = mhc.mask(unknown, "<MIS>")
        return pd.DataFrame({
            "CDR3a": seq("cdr3_TRA"), "CDR3b": seq("cdr3_TRB"),
            "peptide": seq("epitope"), "MHC": mhc,
            "binder": df["binder"].to_numpy() if "binder" in df else np.ones(len(df), int)})

    # ------------------------------------------------------------------ predict
    def predict(self, model, df, device="cpu", **kwargs):
        import tempfile
        from src.multiTrans import TCRDataset, get_logproba
        tok, mhctok = self._build_tokenizers()
        frame = self._tulip_frame(df).reset_index(drop=True)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            tmp = fh.name
        frame.to_csv(tmp, index=False)
        model = model.to(device).eval()
        aligned = np.full(len(df), np.nan)
        try:
            for pep in list(pd.unique(frame["peptide"])):
                ds = TCRDataset(tmp, tok, device, target_peptide=pep, mhctok=mhctok)
                if len(ds) == 0:
                    continue
                exact = np.asarray(ds.df["peptide"].astype(str).values) == str(pep)
                score_e, _sa, _sb = get_logproba(ds, model,
                                                 ignore_index=tok.pad_token_id)
                idx = ds.df.index.to_numpy()[exact]
                aligned[idx] = np.asarray(score_e, dtype=float)[exact]
        finally:
            os.unlink(tmp)
        return aligned

    # ------------------------------------------------------------------ QCAI
    def _qcai_model(self, model):
        from tcrmodel import models, tokenizers
        if self._qcai is None:
            aa = tokenizers.amino_acids(weight=os.path.join(self.tulip_root, "aatok"))
            mh = tokenizers.mhc(weight=os.path.join(
                self.tulip_root, "nomhctok" if self.nomhc else "mhctok"))
            self._qcai = models.Tulip(
                config=_QCAI_CFG, max_length=50,
                aa_vocab_size=len(aa._tokenizer.get_vocab()),
                mhc_vocab_size=len(mh._tokenizer.get_vocab()), pad_id=aa.pad_token_id)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        self._qcai.load_state_dict(state, strict=True)
        return self._qcai

    def _set_mhc_flow(self, tracks, multihead_reduce="max", discard_ratio=0.9):
        from posthoc import solvers
        clip = (0, 1)
        tracks[("QCAI", "mhc")].flow.set_flow(
            solvers.GradCrossAttnRollout(discard_ratio=discard_ratio,
                                         multihead_reduce=multihead_reduce,
                                         residual_connect=True, norm=True, clip=clip,
                                         compress_reduce=lambda x, dim=1: x[:, 0]),
            solvers.QuantifyQueryIn(reduce_method="sum", norm=True, clip=clip),
            solvers.GradCrossAttnRollout(discard_ratio=discard_ratio,
                                         multihead_reduce=multihead_reduce,
                                         residual_connect=True, norm=True, clip=clip,
                                         compress_reduce=lambda x, dim=1: x[:, 0]),
            solvers.QuantifyQueryIn(reduce_method="sum", norm=True, clip=clip))
        tracks[("QCAI", "mhc")].flow.set_collect(lambda x: x.flatten(1))

    def _attribute_qcai(self, model, df, device="cpu", batch_size=32,
                        multihead_reduce="max"):
        import tempfile

        import torch.nn.functional as F
        from posthoc import FlowCollector, ModelToolKit
        import posthoc_utils as pu
        from tcrmodel import data, tokenizers

        # QCAI's flow collector accumulates host-side arrays, so it runs on CPU (the
        # QCAI-side model is a small separate copy of the live weights).
        device = "cpu"
        aa = tokenizers.amino_acids(weight=os.path.join(self.tulip_root, "aatok"))
        mh = tokenizers.mhc(weight=os.path.join(
            self.tulip_root, "nomhctok" if self.nomhc else "mhctok"))
        tulip = self._qcai_model(model).to(device).eval()

        node = ModelToolKit(tulip)
        tracks = {}
        for f in pu.track_builders.values():
            tracks.update(f(node))
        if not self.nomhc:
            tracks[("QCAI", "mhc")] = node.tracks.add(
                node.nodes.search_modules("decoderE->crossattention->self->Dropout"),
                node.nodes.search_modules("decoderE->crossattention->self->key"))

        frame = self._tulip_frame(df).reset_index(drop=True)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            csv = fh.name
        frame.to_csv(csv, index=False)
        try:
            dataset = data.TCRDataset(csv, aa, device=device, mhctok=mh)
            loader = torch.utils.data.DataLoader(
                dataset=dataset, batch_size=batch_size, shuffle=False,
                collate_fn=dataset.all2allmhc_collate_function)

            def criterion(output, gts):
                oa, ob, oe = output
                a_in, b_in, e_in = gts
                loss = ((oa * F.one_hot(a_in, oa.shape[-1])).sum()
                        + (ob * F.one_hot(b_in, ob.shape[-1])).sum()
                        + (oe * F.one_hot(e_in, oe.shape[-1])).sum())
                return -loss

            collector = FlowCollector(node)
            for peptide, alpha, beta, binder, mhc in loader:
                a_in, a_m = alpha["input_ids"], alpha["attention_mask"]
                b_in, b_m = beta["input_ids"], beta["attention_mask"]
                e_in, e_m = peptide["input_ids"], peptide["attention_mask"]
                node.model_hook.clean()
                tulip.zero_grad()
                out = tulip(input_ids=(a_in, b_in, e_in),
                            attention_mask=(a_m, b_m, e_m), labels=binder, mhc=mhc,
                            output_hidden_states=True, output_attentions=True)
                criterion(out, (a_in, b_in, e_in)).backward()
                pu.set_flow(pu.flow_builders, tracks, alen=a_in.size(-1),
                            blen=b_in.size(-1), multihead_reduce=multihead_reduce)
                if not self.nomhc:
                    self._set_mhc_flow(tracks, multihead_reduce)
                collector.collect()
        finally:
            os.unlink(csv)

        def flatten(batches):
            rows = []
            for b in batches:
                arr = np.asarray(b)
                rows.extend(arr[i] for i in range(arr.shape[0]))
            return rows

        epi = flatten(collector.collects[0])
        alp = flatten(collector.collects[1])
        bet = flatten(collector.collects[2])
        mhc_rel = flatten(collector.collects[3]) if not self.nomhc else None

        out = {}
        for i in range(len(frame)):
            entries = [entry("peptide", frame.peptide.iloc[i], epi[i][1:]),
                       entry("CDR3a", frame.CDR3a.iloc[i], alp[i][1:]),
                       entry("CDR3b", frame.CDR3b.iloc[i], bet[i][1:])]
            if mhc_rel is not None:
                allele = str(frame.MHC.iloc[i])
                entries.append(entry("MHC", allele,
                                     np.repeat(float(np.ravel(mhc_rel[i])[0]), len(allele)),
                                     single_token=True))
            out[i] = normalise(entries)
        return out

    # ------------------------------------------------------------------ attribute
    def attribute(self, model, method, df, device="cpu", **kwargs):
        if method in ("tulip_qcai_mhc", "tulip_qcai_nomhc"):
            return self._attribute_qcai(model, df, device=device)
        if method == "tulip_attnlrp_mhc":
            from ..interps.tulip_attnlrp import attribute_tulip_attnlrp
            return attribute_tulip_attnlrp(self, model, df, device=device)
        raise ValueError(f"{self.name} does not support {method!r}")

    # ------------------------------------------------------------------ train
    def train(self, train_dir, test_dir=None, tracker=None, seed=0, epochs=1,
              track_every=1, batch_size=512, lr=1e-4, masking_proba=0.0,
              layout=None, perf=True, device=None, **kwargs):
        import torch.nn as nn
        import torch.optim as optim
        from src.multiTrans import MyMasking, TCRDataset, train_unsupervised

        seed_everything(seed)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok, mhctok = self._build_tokenizers()
        model = self.build(seed=seed).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.NLLLoss(ignore_index=tok.pad_token_id, reduction="sum")
        masker = MyMasking(tok, mlm_probability=0.15)

        ds = TCRDataset(train_dir, tok, device, mhctok=mhctok)
        ds.set_chain_masking_proba(proba=masking_proba)
        loader = torch.utils.data.DataLoader(
            dataset=ds, batch_size=batch_size, shuffle=True,
            collate_fn=ds.all2allmhc_collate_function)

        def checkpoint(key, epoch):
            acc = None
            if perf and test_dir:
                try:
                    acc = self._perf_step(model, key, epoch, tracker, layout, test_dir,
                                          device)
                except Exception as e:  # noqa: BLE001
                    print(f"  [perf] failed at {key}: {e!r}", file=sys.stderr)
            if tracker is not None:
                tracker.step(model, key=key, accuracy=acc)
            if layout is not None:
                model.save_pretrained(os.path.join(layout.checkpoints_dir(), key))

        checkpoint("init_0000", 0)
        for epoch in range(epochs):
            model.train()
            train_unsupervised(model, optimizer, masker, loader, criterion)
            if epoch % track_every == 0 or epoch == epochs - 1:
                checkpoint(f"epoch_{epoch:04d}", epoch)
        if tracker is not None:
            tracker.close()
        return model

    def _perf_step(self, model, key, epoch, tracker, layout, test_dir, device):
        from ..eval import performance as P
        test_df = pd.read_csv(test_dir)
        common = pd.DataFrame({
            "cdr3_TRA": test_df["CDR3a"], "cdr3_TRB": test_df["CDR3b"],
            "epitope": test_df["peptide"], "MHC": test_df.get("MHC", "<MIS>"),
            "binder": test_df["binder"]})
        scores = self.predict(model, common, device=device)
        pred = pd.DataFrame({"peptide": common["epitope"], "label": common["binder"],
                             "score": scores}).dropna(subset=["score"])
        row = {"key": key, "epoch": epoch}
        macro = P.macro_row(pred)
        row.update({k: macro[k] for k in
                    ["roc_auc", "roc_auc_fpr01", "accuracy", "f1", "threshold"]})
        acc = None
        if getattr(tracker, "track_set", "") == "tcrxai":
            tcr_scores = self.predict(model, tracker.track_df, device=device)
            thr = macro["threshold"]
            acc = P.called_positive(tcr_scores, thr)
            row["acc_tcrxai"] = float(np.nanmean(acc))
            row["n_tcrxai"] = int(np.isfinite(acc).sum())
        if layout is not None:
            P.append_csv(layout.performance_csv(), row)
        return acc
