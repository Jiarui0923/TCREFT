"""AttnLRP mechanics for the attention-based models (MixTCRpred, TULIP)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

MIXTCRPRED_CONFIG_NOTE = (
    "AttnLRP rules are applied to the attention itself (the two bilinear matmuls and the "
    "softmax in scaled_dot_product, via lxt.explicit.functional), which is the part AttnLRP "
    "contributes over plain LRP. Linear layers use autograd's exact Taylor term. The LXT "
    "EpsilonRule composite over nn.Linear was measured and rejected: MixTCRpred's classifier "
    "head projects 12160 to 128, many pre-activations sit near zero, and the 1/(z+eps) "
    "denominator drives relevance to about 1e15 to 1e22 regardless of epsilon. The chosen "
    "configuration leaves predictions bit-identical to the unpatched model."
)


def disable_inplace(model):
    """Turn off in-place activations so LRP can read back pre-activation tensors."""
    n = 0
    for m in model.modules():
        if getattr(m, "inplace", False):
            m.inplace = False
            n += 1
    return n


def patch_mixtcrpred_attention():
    """Swap MixTCRpred's `scaled_dot_product` for an AttnLRP-aware version."""
    import lxt.explicit.functional as lf
    import src.models as M

    orig_sdp = M.scaled_dot_product
    orig_softmax = getattr(M.F, "softmax")

    def lrp_scaled_dot_product(q, k, v, mask=None):
        d_k = q.size()[-1]
        attn_logits = lf.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            # Upstream fills masked logits with -9e15, which propagates into LXT's softmax
            # LRP rule and blows relevance up. -1e4 is already exp()-> 0 in float32, so the
            # forward softmax is numerically identical while LRP stays stable.
            attn_logits = attn_logits.masked_fill(mask == 0, -1e4)
        attention = lf.softmax(attn_logits, dim=-1)
        values = lf.matmul(attention, v)
        return values, attention

    M.scaled_dot_product = lrp_scaled_dot_product

    def undo():
        M.scaled_dot_product = orig_sdp
        M.F.softmax = orig_softmax

    return undo


def mixtcrpred_relevance(model, inp_data, target_class=1, seed_with_value=False):
    """Per-token AttnLRP relevance for one MixTCRpred batch."""
    embeds = {"outs": []}
    handles = []

    def hook(module, args, output):
        output.requires_grad_(True)
        output.retain_grad()
        embeds["outs"].append(output)
        return output

    handles.append(model.embedding_tok.register_forward_hook(hook))
    try:
        model.zero_grad()
        logits = model(inp_data, mask=True)
        sel = logits[:, target_class]
        grad = sel.detach() if seed_with_value else torch.ones_like(sel)
        sel.backward(gradient=grad)
    finally:
        for h in handles:
            h.remove()

    rel = []
    for e in embeds["outs"]:
        rel.append(None if e.grad is None else (e * e.grad).sum(-1).detach())
    return rel, logits.detach()
