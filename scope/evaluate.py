"""Evaluation: S-measure, mean E-measure, weighted F-measure, MAE (py_sod_metrics),
with optional flip + multi-scale TTA, plus `false_positive_rate` for folders of negative images."""
from __future__ import annotations

import os
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CODTest


@torch.no_grad()
def predict(model, x: torch.Tensor, scales: Sequence[float] = (1.0,), flip: bool = False) -> torch.Tensor:
    """Returns probability map at the input resolution, (B,1,H,W)."""
    H, W = x.shape[-2:]
    acc, n = 0, 0
    pt = int(getattr(getattr(model, "bb", None), "patch", 16))
    for s in scales:
        hs = max(pt, int(round(H * s / pt)) * pt)
        ws = max(pt, int(round(W * s / pt)) * pt)
        xs = x if (hs, ws) == (H, W) else F.interpolate(x, size=(hs, ws), mode="bilinear", align_corners=False)
        for fl in ([False, True] if flip else [False]):
            xi = xs.flip(-1) if fl else xs
            lg = model(xi)["logit"]
            if fl:
                lg = lg.flip(-1)
            acc = acc + F.interpolate(torch.sigmoid(lg.float()), size=(H, W), mode="bilinear", align_corners=False)
            n += 1
    return acc / n


@torch.no_grad()
def evaluate_dataset(model, root: str, size: int = 512, scales=(1.0,), flip=False, device="cuda",
                     save_dir: str | None = None, batch_size: int = 8, workers: int = 4) -> Dict[str, float]:
    import py_sod_metrics as M
    ds = CODTest(root, size)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers)  # per-image original size
    sm, em, fm, mae = M.Smeasure(), M.Emeasure(), M.WeightedFmeasure(), M.MAE()
    model.eval()
    for x, gt, stem, hw in dl:
        x = x.to(device)
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu",
                            dtype=torch.bfloat16, enabled="cuda" in str(device)):
            p = predict(model, x, scales, flip)
        h, w = int(hw[0]), int(hw[1])
        p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        pred = (p * 255).round().astype(np.uint8)
        g = gt[0].numpy().astype(np.uint8)
        for m in (sm, em, fm, mae):
            m.step(pred=pred, gt=g)
        if save_dir:
            import cv2
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, stem[0] + ".png"), pred)
    res = {"Sm": sm.get_results()["sm"], "Em": em.get_results()["em"]["curve"].mean(),
           "Fw": fm.get_results()["wfm"], "MAE": mae.get_results()["mae"]}
    return {k: float(v) for k, v in res.items()}


@torch.no_grad()
def false_positive_rate(model, img_dir: str, size: int = 512, device="cuda", area_thr: float = 0.002,
                        prob_thr: float = 0.5) -> Dict[str, float]:
    """Fraction of NEGATIVE images (no camouflaged object) on which the model still outputs an object.
    `mask_fp`: predicted foreground area (prob>prob_thr) exceeds `area_thr` of the image.
    `presence_fp`: presence head probability > 0.5 (only if the model has a presence head)."""
    import cv2
    from .data import MEAN, STD, _list
    model.eval()
    n = mask_fp = pres_fp = 0
    for f in _list(img_dir):
        im = cv2.cvtColor(cv2.imread(os.path.join(img_dir, f)), cv2.COLOR_BGR2RGB)
        x = cv2.resize(im, (size, size)).astype(np.float32) / 255.0
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())[None].to(device)
        out = model(x)
        mask_fp += int((torch.sigmoid(out["logit"].float()) > prob_thr).float().mean() > area_thr)
        if "presence" in out:
            pres_fp += int(torch.sigmoid(out["presence"].float()).item() > 0.5)
        n += 1
    return {"n": n, "mask_fp": mask_fp / max(n, 1), "presence_fp": (pres_fp / max(n, 1)) if getattr(model, "presence", None) is not None else float("nan")}
