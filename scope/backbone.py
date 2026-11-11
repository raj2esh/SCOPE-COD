"""Backbone wrappers: foundation ViT (DINOv3 / DINOv2 via HF) + frequency-gated LoRA.

Design notes
------------
* Intermediate features are captured with forward hooks on the transformer blocks, so the
  wrapper works for any HF ViT (DINOv3, DINOv2, ...) even when `output_hidden_states` is not
  implemented.
* LoRA is injected into q/v projections (names: q_proj/v_proj, query/value, or fused qkv).
* NOVELTY (N1) -- Frequency-Conditioned LoRA: each LoRA branch is multiplied by a per-token
  gate predicted from high-frequency image statistics (see modules.FreqGate). The gate is
  handed to the wrappers through a shared `GateContext` before every forward pass.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class GateContext:
    """Shared mutable holder for the per-layer token gates of the current forward pass."""

    def __init__(self):
        self.gates: Optional[torch.Tensor] = None  # (B, L, H*W) or None
        self.hw: int = 0
        self.enabled_lora: bool = True  # False -> teacher pass (adapters off)


class LoRALinear(nn.Module):
    """y = W x + gate * (B A x) * (alpha / r).  Wraps an existing nn.Linear (frozen)."""

    def __init__(self, base: nn.Linear, ctx: GateContext, layer_idx: int, r: int = 16,
                 alpha: float = 16.0, dropout: float = 0.0, out_slice: Optional[slice] = None):
        super().__init__()
        self.base = base
        self.ctx = ctx
        self.layer_idx = layer_idx
        self.r = r
        self.scale = alpha / r
        self.out_slice = out_slice  # for fused qkv: which output slice receives the delta
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        out_f = base.out_features if out_slice is None else (out_slice.stop - out_slice.start)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.ctx.enabled_lora:
            return y
        delta = self.lora_B(self.lora_A(self.drop(x))) * self.scale
        g = self.ctx.gates
        if g is not None:
            B, N, _ = x.shape
            hw = self.ctx.hw
            gl = g[:, self.layer_idx].unsqueeze(-1).to(delta.dtype)  # (B, HW, 1)
            prefix = N - hw
            if prefix > 0:  # cls / register tokens: neutral gate
                gl = torch.cat([torch.ones(B, prefix, 1, device=gl.device, dtype=gl.dtype), gl], 1)
            delta = delta * gl
        if self.out_slice is not None:
            pad = torch.zeros_like(y)
            pad[..., self.out_slice] = delta
            delta = pad
        return y + delta


def _find_blocks(model: nn.Module) -> nn.ModuleList:
    """Return the longest nn.ModuleList (the transformer blocks)."""
    best = None
    for m in model.modules():
        if isinstance(m, nn.ModuleList) and (best is None or len(m) > len(best)):
            best = m
    assert best is not None, "could not locate transformer blocks"
    return best


_TARGETS = {"q_proj", "v_proj", "query", "value"}


def inject_lora(blocks: nn.ModuleList, ctx: GateContext, r: int, alpha: float, dropout: float) -> int:
    n = 0
    for li, blk in enumerate(blocks):
        for name, mod in list(blk.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and cname in _TARGETS:
                    setattr(mod, cname, LoRALinear(child, ctx, li, r, alpha, dropout))
                    n += 1
                elif isinstance(child, nn.Linear) and cname == "qkv":
                    d = child.out_features // 3
                    # adapt q (0:d) and v (2d:3d) of the fused projection
                    w = LoRALinear(child, ctx, li, r, alpha, dropout, out_slice=slice(0, d))
                    setattr(mod, cname, w)
                    n += 1
    return n


class TinyViT(nn.Module):
    """Randomly initialised mini ViT with the same interface as the HF wrappers (for tests)."""

    def __init__(self, dim=64, depth=4, heads=4, patch=16, n_prefix=1):
        super().__init__()
        self.patch = patch
        self.n_prefix = n_prefix
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.prefix = nn.Parameter(torch.zeros(1, n_prefix, dim))
        self.layer = nn.ModuleList([_TinyBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.config = type("C", (), {"hidden_size": dim, "num_hidden_layers": depth})()

    def forward(self, pixel_values):
        x = self.embed(pixel_values).flatten(2).transpose(1, 2)
        x = torch.cat([self.prefix.expand(x.shape[0], -1, -1), x], 1)
        for blk in self.layer:
            x = blk(x)
        return type("O", (), {"last_hidden_state": self.norm(x)})()


class _TinyAttn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        sp = lambda t: t.view(B, N, self.h, D // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(sp(self.q_proj(x)), sp(self.k_proj(x)), sp(self.v_proj(x)))
        return self.o_proj(o.transpose(1, 2).reshape(B, N, D))


class _TinyBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class FoundationBackbone(nn.Module):
    """Frozen foundation ViT + frequency-gated LoRA, returning 4 multi-layer 1/16 feature maps."""

    def __init__(self, name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m", lora_r: int = 16,
                 lora_alpha: float = 16.0, lora_dropout: float = 0.0, unfreeze_last_n: int = 0,
                 out_layers: Optional[Sequence[int]] = None, tiny_cfg: Optional[dict] = None,
                 hf_model: Optional[nn.Module] = None):
        super().__init__()
        self.ctx = GateContext()
        if name == "tiny":
            self.vit = TinyViT(**(tiny_cfg or {}))
            self.patch = self.vit.patch
        else:
            if hf_model is None:
                from transformers import AutoModel
                hf_model = AutoModel.from_pretrained(name)
            self.vit = hf_model
            cfg = hf_model.config
            self.patch = getattr(cfg, "patch_size", 16)
        for p in self.vit.parameters():
            p.requires_grad = False
        self.blocks = _find_blocks(self.vit)
        self.depth = len(self.blocks)
        self.dim = self.vit.config.hidden_size
        d = self.depth
        self.out_layers = list(out_layers) if out_layers else [d // 4 - 1, d // 2 - 1, 3 * d // 4 - 1, d - 1]
        self.n_lora = 0
        if lora_r > 0:
            self.n_lora = inject_lora(self.blocks, self.ctx, lora_r, lora_alpha, lora_dropout)
        for blk in list(self.blocks)[max(0, d - unfreeze_last_n):] if unfreeze_last_n > 0 else []:
            for p in blk.parameters():
                p.requires_grad = True
        self._feats: List[torch.Tensor] = []
        for i in self.out_layers:
            self.blocks[i].register_forward_hook(self._hook)
        self.n_prefix_hint = None

    def _hook(self, module, inp, out):
        self._feats.append(out[0] if isinstance(out, (tuple, list)) else out)

    def forward(self, x: torch.Tensor, gates: Optional[torch.Tensor] = None, lora: bool = True):
        B, _, H, W = x.shape
        h, w = H // self.patch, W // self.patch
        self.ctx.gates, self.ctx.hw, self.ctx.enabled_lora = gates, h * w, lora
        self._feats = []
        out = self.vit(pixel_values=x)
        feats = self._feats
        self._feats = []
        maps, cls = [], None
        for t in feats:
            prefix = t.shape[1] - h * w
            if cls is None and prefix > 0:
                pass
            maps.append(t[:, prefix:].transpose(1, 2).reshape(B, -1, h, w))
        last = getattr(out, "last_hidden_state", None)
        if last is None:
            last = feats[-1]
        prefix = last.shape[1] - h * w
        cls = last[:, 0]
        patch_tokens = last[:, prefix:]
        self.ctx.gates = None
        return maps, cls, patch_tokens

    def lora_parameters(self):
        for m in self.modules():
            if isinstance(m, LoRALinear):
                yield from m.lora_A.parameters()
                yield from m.lora_B.parameters()
