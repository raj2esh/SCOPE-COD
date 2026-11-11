from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def structure_loss(logit: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Edge-weighted BCE + weighted IoU (F3Net / PraNet), per-sample mean."""
    w = 1 + 5 * (F.avg_pool2d(mask, 31, 1, 15) - mask).abs()
    bce = F.binary_cross_entropy_with_logits(logit, mask, reduction="none")
    wbce = (w * bce).sum((2, 3)) / w.sum((2, 3))
    p = torch.sigmoid(logit)
    inter = (p * mask * w).sum((2, 3))
    union = ((p + mask) * w).sum((2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def make_edge(mask: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Soft boundary band from the GT mask (morphological gradient)."""
    dil = F.max_pool2d(mask, k, 1, k // 2)
    ero = -F.max_pool2d(-mask, k, 1, k // 2)
    return (dil - ero).clamp(0, 1)


def dice_bce(logit, target):
    bce = F.binary_cross_entropy_with_logits(logit, target)
    p = torch.sigmoid(logit)
    inter = (p * target).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
    return bce + dice.mean()


def gram_anchor_loss(student: torch.Tensor, teacher: torch.Tensor, n_tok: int = 256) -> torch.Tensor:
    """DINOv3-style Gram anchoring used as a *forgetting regulariser* during adaptation:
    keep the patch-similarity structure of the adapted backbone close to the frozen one."""
    B, N, _ = student.shape
    idx = torch.randperm(N, device=student.device)[: min(n_tok, N)]
    s = F.normalize(student[:, idx].float(), dim=-1)
    t = F.normalize(teacher[:, idx].float(), dim=-1)
    gs, gt = s @ s.transpose(1, 2), t @ t.transpose(1, 2)
    return (gs - gt).pow(2).mean()


class SCOPELoss:
    def __init__(self, w_ds=(0.25, 0.5, 0.75, 1.0), w_edge=0.5, w_pres=0.1, w_gram=0.0):
        self.w_ds, self.w_edge, self.w_pres, self.w_gram = w_ds, w_edge, w_pres, w_gram

    def __call__(self, out: Dict[str, torch.Tensor], mask: torch.Tensor, has_obj: torch.Tensor,
                 teacher_tokens=None) -> Dict[str, torch.Tensor]:
        L: Dict[str, torch.Tensor] = {}
        full = structure_loss(out["logit"], mask)
        tot = self.w_ds[3] * full
        for k, w in zip(("logit16", "logit8", "logit4"), self.w_ds[:3]):
            lg = F.interpolate(out[k], size=mask.shape[-2:], mode="bilinear", align_corners=False)
            tot = tot + w * structure_loss(lg, mask)
        # extra supervision on the refined 1/2-res map, at its native resolution
        m2 = F.interpolate(mask, size=out["logit2"].shape[-2:], mode="bilinear", align_corners=False)
        tot = tot + 0.5 * structure_loss(out["logit2"], m2)
        L["seg"] = tot
        if "edge4" in out:
            e = make_edge(F.interpolate(mask, size=out["edge4"].shape[-2:], mode="bilinear", align_corners=False))
            L["edge"] = self.w_edge * dice_bce(out["edge4"], e)
        if "presence" in out:
            L["pres"] = self.w_pres * F.binary_cross_entropy_with_logits(out["presence"], has_obj.float())
        if self.w_gram > 0 and teacher_tokens is not None:
            L["gram"] = self.w_gram * gram_anchor_loss(out["_patch_tokens"], teacher_tokens)
        L["total"] = sum(L.values())
        return L
