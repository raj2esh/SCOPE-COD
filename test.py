"""Evaluate a checkpoint:  python test.py --ckpt runs/full/ema.pt --data_root DATA --sets COD10K,CAMO,NC4K --tta"""
import argparse
import json

import torch

from scope.evaluate import evaluate_dataset, false_positive_rate
from scope.model import SCOPEConfig, SCOPECOD

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data_root", required=True)
p.add_argument("--sets", default="CAMO,COD10K,NC4K,CHAMELEON")
p.add_argument("--size", type=int, default=512)
p.add_argument("--tta", action="store_true", help="flip + scales 0.75/1.0/1.25")
p.add_argument("--save_dir", default="")
p.add_argument("--neg_dir", default="", help="folder of images WITHOUT camouflaged objects -> false-positive rate")
a = p.parse_args()

ck = torch.load(a.ckpt, map_location="cpu")
cfg = SCOPEConfig(**ck["cfg"])
model = SCOPECOD(cfg)
missing, unexpected = model.load_state_dict(ck["model"], strict=False)
assert not unexpected, unexpected
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
res = {}
for s in a.sets.split(","):
    res[s] = evaluate_dataset(model, f"{a.data_root}/TestDataset/{s}", a.size,
                              scales=(0.75, 1.0, 1.25) if a.tta else (1.0,), flip=a.tta, device=dev,
                              save_dir=f"{a.save_dir}/{s}" if a.save_dir else None)
    print(s, res[s])
if a.neg_dir:
    res["negatives"] = false_positive_rate(model, a.neg_dir, a.size, dev)
    print("negatives", res["negatives"])
print(json.dumps(res, indent=2))
