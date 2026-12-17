"""On-the-fly ESM embedding for TCR-SRIM, matching the precomputed store."""
from __future__ import annotations

import torch

PLM_MODEL_IDS = {
    "esm2_t6_8M_UR50D": "facebook/esm2_t6_8M_UR50D",
    "esm2_t12_35M_UR50D": "facebook/esm2_t12_35M_UR50D",
    "esm2_t30_150M_UR50D": "facebook/esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D": "facebook/esm2_t33_650M_UR50D",
    "esm1b_t33_650M_UR50S": "facebook/esm1b_t33_650M_UR50S",
}


class ESMEmbedder:
    def __init__(self, plm="esm2_t6_8M_UR50D", device="cpu"):
        from transformers import AutoTokenizer, EsmForMaskedLM
        model_id = PLM_MODEL_IDS.get(plm, plm)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = EsmForMaskedLM.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.hidden_dim = self.model.config.hidden_size

    @torch.no_grad()
    def embed(self, seqs, max_length=None, batch_size=256):
        """Return (hidden_states [N, L, H], attention_mask [N, L]) for a list of sequences."""
        seqs = [str(s) for s in seqs]
        if max_length is None:
            max_length = max((len(s) for s in seqs), default=1) + 2
        hs_all, am_all = [], []
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i:i + batch_size]
            inputs = self.tokenizer(chunk, return_tensors="pt", padding="max_length",
                                    max_length=max_length, truncation=True).to(self.device)
            hs = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
            hs_all.append(hs.cpu().float())
            am_all.append(inputs["attention_mask"].cpu().float())
        return torch.cat(hs_all), torch.cat(am_all)
