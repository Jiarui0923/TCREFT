"""AttnLRP-style relevance for TULIP."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from .base import entry, normalise


def _find_embedding_modules(tulip):
    mods = {}
    for name, mod in tulip.named_modules():
        if name.endswith("encoderA.embeddings"):
            mods["CDR3a"] = mod
        elif name.endswith("encoderB.embeddings"):
            mods["CDR3b"] = mod
        elif name.endswith("decoderE.bert.embeddings"):
            mods["peptide"] = mod
        elif name.endswith("mhc_embeddings"):
            mods["MHC"] = mod
    return mods


def attribute_tulip_attnlrp(adaptor, model, df, device="cpu", batch_size=32):
    from tcrmodel import data, tokenizers

    device = "cpu"  # the QCAI-side model is small; hooks and grads run on CPU
    aa = tokenizers.amino_acids(weight=os.path.join(adaptor.tulip_root, "aatok"))
    mh = tokenizers.mhc(weight=os.path.join(
        adaptor.tulip_root, "nomhctok" if adaptor.nomhc else "mhctok"))
    tulip = adaptor._qcai_model(model).to(device).eval()
    mods = _find_embedding_modules(tulip)

    frame = adaptor._tulip_frame(df).reset_index(drop=True)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        csv = fh.name
    frame.to_csv(csv, index=False)
    out = {}
    try:
        dataset = data.TCRDataset(csv, aa, device=device, mhctok=mh)
        loader = torch.utils.data.DataLoader(
            dataset=dataset, batch_size=batch_size, shuffle=False,
            collate_fn=dataset.all2allmhc_collate_function)
        row = 0
        for peptide, alpha, beta, binder, mhc in loader:
            captured = {}
            handles = []

            def _mk(name):
                def hook(m, inp, o):
                    o.requires_grad_(True)
                    o.retain_grad()
                    captured[name] = o
                    return o
                return hook

            for name, mod in mods.items():
                handles.append(mod.register_forward_hook(_mk(name)))
            tulip.zero_grad()
            pred = tulip(input_ids=(alpha["input_ids"], beta["input_ids"],
                                    peptide["input_ids"]),
                         attention_mask=(alpha["attention_mask"], beta["attention_mask"],
                                         peptide["attention_mask"]),
                         labels=binder, mhc=mhc, output_hidden_states=True,
                         output_attentions=True)
            e_in = peptide["input_ids"]
            pred_e = pred[2]
            obj = (pred_e * F.one_hot(e_in, pred_e.shape[-1])).sum()
            obj.backward()
            for h in handles:
                h.remove()

            rel = {}
            for name, o in captured.items():
                rel[name] = (None if o.grad is None
                             else (o * o.grad).sum(-1).detach().cpu().numpy())
            for bi in range(e_in.shape[0]):
                sa, sb, se = (str(frame.CDR3a.iloc[row]), str(frame.CDR3b.iloc[row]),
                              str(frame.peptide.iloc[row]))
                entries = []
                if rel.get("peptide") is not None:
                    entries.append(entry("peptide", se, rel["peptide"][bi][1:1 + len(se)]))
                if rel.get("CDR3a") is not None:
                    entries.append(entry("CDR3a", sa, rel["CDR3a"][bi][1:1 + len(sa)]))
                if rel.get("CDR3b") is not None:
                    entries.append(entry("CDR3b", sb, rel["CDR3b"][bi][1:1 + len(sb)]))
                if not adaptor.nomhc and rel.get("MHC") is not None:
                    allele = str(frame.MHC.iloc[row])
                    entries.append(entry("MHC", allele,
                                         np.repeat(float(np.ravel(rel["MHC"][bi])[0]),
                                                   len(allele)), single_token=True))
                out[row] = normalise(entries)
                row += 1
    finally:
        os.unlink(csv)
    return out
