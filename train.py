"""Train SCOPE-COD.  Single GPU:   python train.py --data_root DATA --out runs/exp
Multi-GPU (DDP):  CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nproc_per_node=6 train.py ...
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from scope.data import CODTrain
from scope.evaluate import evaluate_dataset
from scope.losses import SCOPELoss
from scope.model import SCOPEConfig, SCOPECOD


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backbone", default="facebook/dinov3-vitl16-pretrain-lvd1689m",
                   help="HF id (DINOv3 gated -> needs `huggingface-cli login`; fallback facebook/dinov2-large) or 'tiny'")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=8, help="per-GPU batch size")
    p.add_argument("--lr", type=float, default=3e-4, help="decoder / new modules")
    p.add_argument("--lr_lora", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--eval_sets", default="COD10K,CAMO,NC4K")
    # architecture switches (ablations)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--unfreeze_last_n", type=int, default=0)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--no_fgate", action="store_true")
    p.add_argument("--no_cssm", action="store_true")
    p.add_argument("--no_urr", action="store_true")
    p.add_argument("--no_edge", action="store_true")
    p.add_argument("--no_presence", action="store_true")
    p.add_argument("--urr_ratio", type=float, default=0.12)
    # losses
    p.add_argument("--gram_w", type=float, default=0.0, help=">0 enables Gram anchoring")
    p.add_argument("--use_negatives", action="store_true")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--resume", default="")
    p.add_argument("--max_iters", type=int, default=0, help="debug: stop early")
    return p.parse_args()


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap(self, model):
        """Swap shadow <-> live weights (call twice to restore)."""
        for n, p in model.named_parameters():
            if n in self.shadow:
                tmp = p.detach().clone()
                p.copy_(self.shadow[n])
                self.shadow[n].copy_(tmp)


def main():
    a = get_args()
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed + rank)
    os.makedirs(a.out, exist_ok=True)
    main_proc = rank == 0

    cfg = SCOPEConfig(backbone=a.backbone, lora_r=a.lora_r, unfreeze_last_n=a.unfreeze_last_n, width=a.width,
                      use_fgate=not a.no_fgate, use_cssm=not a.no_cssm, use_urr=not a.no_urr,
                      use_edge=not a.no_edge, use_presence=not a.no_presence, urr_ratio=a.urr_ratio,
                      tiny=(a.backbone == "tiny"))
    model = SCOPECOD(cfg).to(dev)
    if main_proc:
        json.dump({"cfg": asdict(cfg), "args": vars(a)}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"params: trainable {n_tr/1e6:.2f}M / total {n_all/1e6:.2f}M  (LoRA layers: {model.bb.n_lora})", flush=True)

    lora_ids = {id(p) for p in model.bb.lora_parameters()}
    p_lora = [p for p in model.parameters() if p.requires_grad and id(p) in lora_ids]
    p_bb_ft = [p for n, p in model.bb.named_parameters() if p.requires_grad and id(p) not in lora_ids]
    bb_ids = {id(p) for p in model.bb.parameters()}
    p_head = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    groups = [{"params": p_head, "lr": a.lr}, {"params": p_lora, "lr": a.lr_lora}]
    if p_bb_ft:
        groups.append({"params": p_bb_ft, "lr": a.lr_lora * 0.2})
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.999))

    ds = CODTrain(os.path.join(a.data_root, "TrainDataset"), a.size, a.use_negatives)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, drop_last=True) if ddp else None
    dl = DataLoader(ds, a.bs, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                    pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    total = a.epochs * len(dl)
    crit = SCOPELoss(w_gram=a.gram_w)
    ema = EMA(model, a.ema)
    start_ep, it = 0, 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        ema.shadow = {k: v.to(dev) for k, v in ck["ema"].items()}
        start_ep, it = ck["epoch"], ck["iter"]
    if ddp:
        net = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])] if dev.type == "cuda" else None)
    else:
        net = model

    use_amp = dev.type == "cuda"
    for ep in range(start_ep, a.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        model.bb.vit.eval()  # keep frozen ViT in eval mode (no dropout / stochastic depth)
        t0 = time.time()
        for img, msk, has in dl:
            img, msk, has = img.to(dev, non_blocking=True), msk.to(dev, non_blocking=True), has.to(dev)
            lr_f = (it + 1) / a.warmup if it < a.warmup else 0.5 * (1 + math.cos(math.pi * (it - a.warmup) / max(1, total - a.warmup)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * max(lr_f, 0.01)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = net(img)
                teacher = model.teacher_tokens(img) if a.gram_w > 0 else None
            out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            L = crit(out, msk, has, teacher.float() if teacher is not None else None)
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], a.grad_clip)
            opt.step()
            ema.update(model)
            it += 1
            if main_proc and it % 20 == 0:
                s = " ".join(f"{k}={v.item():.4f}" for k, v in L.items())
                print(f"ep {ep+1}/{a.epochs} it {it}/{total} lr {opt.param_groups[0]['lr']:.2e} {s}", flush=True)
            if a.max_iters and it >= a.max_iters:
                break
        if main_proc:
            print(f"epoch {ep+1} done in {time.time()-t0:.0f}s", flush=True)
            ck = {"model": model.trainable_state_dict(), "opt": opt.state_dict(), "ema": ema.shadow,
                  "epoch": ep + 1, "iter": it, "cfg": asdict(cfg)}
            torch.save(ck, os.path.join(a.out, "last.pt"))
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            if main_proc:
                ema.swap(model)
                res = {}
                for s in a.eval_sets.split(","):
                    d = os.path.join(a.data_root, "TestDataset", s)
                    if os.path.isdir(d):
                        res[s] = evaluate_dataset(model, d, a.size, device=dev)
                        print(f"[eval ep{ep+1}] {s}: {res[s]}", flush=True)
                json.dump(res, open(os.path.join(a.out, f"eval_ep{ep+1}.json"), "w"), indent=2)
                torch.save({"model": model.trainable_state_dict(), "cfg": asdict(cfg)}, os.path.join(a.out, "ema.pt"))
                ema.swap(model)
            if ddp:
                dist.barrier()
        if a.max_iters and it >= a.max_iters:
            break
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
