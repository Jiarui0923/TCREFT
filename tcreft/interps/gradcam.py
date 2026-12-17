"""Grad-CAM mechanics."""
from __future__ import annotations

import torch


def mixtcrpred_cam(model, inp_data, target_class=1):
    """Per-token Grad-CAM for one MixTCRpred batch."""
    outs = []

    def hook(module, args, output):
        output.requires_grad_(True)
        output.retain_grad()
        outs.append(output)
        return output

    handle = model.transformer_encoder.register_forward_hook(hook)
    try:
        model.zero_grad()
        logits = model(inp_data, mask=True)
        logits[:, target_class].sum().backward()
    finally:
        handle.remove()

    cams = []
    for A in outs:
        if A.grad is None:
            cams.append(None)
            continue
        alpha = A.grad.mean(dim=1, keepdim=True)          # [B, 1, C]
        cam = torch.relu((alpha * A).sum(dim=-1))         # [B, L]
        cams.append(cam.detach())
    return cams, logits.detach()
