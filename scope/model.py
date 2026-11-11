"""SCOPE-COD: Statistics-Conditioned, Uncertainty-routed, Presence-aware camouflaged object detector."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import FoundationBackbone
from .modules import CSSM, DetailStream, FreqGate, SimplePyramid, URR, conv_gn


@dataclass
class SCOPEConfig:
    backbone: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    lora_r: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    unfreeze_last_n: int = 0
    width: int = 128
    use_fgate: bool = True       # N1 frequency-conditioned LoRA gates
    use_cssm: bool = True        # N2 center-surround statistics
    use_urr: bool = True         # N3 uncertainty-routed refinement
    use_edge: bool = True        # auxiliary boundary head
    use_presence: bool = True    # presence (existence) head
    urr_ratio: float = 0.12
    urr_iters: int = 2
    tiny: bool = False           # tiny random backbone for tests


class SCOPECOD(nn.Module):
    def __init__(self, cfg: SCOPEConfig, hf_model: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        c = cfg.width
        name = "tiny" if cfg.tiny else cfg.backbone
        self.bb = FoundationBackbone(name, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.unfreeze_last_n,
                                     tiny_cfg=dict(dim=64, depth=4, heads=4) if cfg.tiny else None,
                                     hf_model=hf_model)
        dim = self.bb.dim
        self.fgate = FreqGate(self.bb.depth, self.bb.patch) if (cfg.use_fgate and cfg.lora_r > 0) else None
        self.detail = DetailStream(32, 64, 96)
        self.pyr = SimplePyramid(dim, len(self.bb.out_layers), c)
        self.fuse4 = conv_gn(c + 64, c)
        self.fuse8 = conv_gn(c + 96, c)
        self.cssm4 = CSSM(c) if cfg.use_cssm else nn.Identity()
        self.cssm8 = CSSM(c) if cfg.use_cssm else nn.Identity()
        self.cssm16 = CSSM(c) if cfg.use_cssm else nn.Identity()
        # top-down decoder
        self.d32 = conv_gn(c, c)
        self.d16 = conv_gn(2 * c, c)
        self.d8 = conv_gn(2 * c, c)
        self.d4 = nn.Sequential(conv_gn(2 * c, c), conv_gn(c, c))
        self.h16, self.h8, self.h4 = nn.Conv2d(c, 1, 1), nn.Conv2d(c, 1, 1), nn.Conv2d(c, 1, 1)
        self.h_edge = nn.Sequential(conv_gn(c, c // 2), nn.Conv2d(c // 2, 1, 1)) if cfg.use_edge else None
        self.edge_inj = nn.Conv2d(1, c, 1) if cfg.use_edge else None
        if self.edge_inj is not None:
            nn.init.zeros_(self.edge_inj.weight)
        self.urr = URR(c, 32, ratio=cfg.urr_ratio, iters=cfg.urr_iters) if cfg.use_urr else None
        self.h2 = nn.Conv2d(32, 1, 1) if not cfg.use_urr else None  # fallback head at 1/2
        self.presence = nn.Sequential(nn.Linear(dim + c, 256), nn.GELU(), nn.Linear(256, 1)) if cfg.use_presence else None

    # ------------------------------------------------------------------
    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names or k.split(".")[0] != "bb"
                or "lora_" in k}

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        gates = self.fgate(x) if self.fgate is not None else None
        maps, cls, patch_tok = self.bb(x, gates, lora=True)
        f4, f8, f16, f32 = self.pyr(maps)
        d2, d4_, d8_ = self.detail(x)
        # backbones with patch size != 16 (e.g. DINOv2, patch 14): the token grid defines the pyramid,
        # the CNN detail stream is resampled onto it (no-op for patch 16)
        rs = lambda t, ref: t if t.shape[-2:] == ref.shape[-2:] else F.interpolate(
            t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d4_, d8_ = rs(d4_, f4), rs(d8_, f8)
        f4 = self.cssm4(self.fuse4(torch.cat([f4, d4_], 1)))
        f8 = self.cssm8(self.fuse8(torch.cat([f8, d8_], 1)))
        f16 = self.cssm16(f16)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        p32 = self.d32(f32)
        p16 = self.d16(torch.cat([up(p32, f16), f16], 1))
        p8 = self.d8(torch.cat([up(p16, f8), f8], 1))
        p4 = self.d4(torch.cat([up(p8, f4), f4], 1))
        out = {"logit16": self.h16(p16), "logit8": self.h8(p8)}
        if self.h_edge is not None:
            edge = self.h_edge(p4)
            out["edge4"] = edge
            p4 = p4 + self.edge_inj(torch.sigmoid(edge))
        logit4 = self.h4(p4)
        out["logit4"] = logit4
        if self.urr is not None:
            out["logit2"] = self.urr(logit4, p4, d2)
        else:
            out["logit2"] = up(logit4, d2) + self.h2(d2)
        out["logit"] = F.interpolate(out["logit2"], size=x.shape[-2:], mode="bilinear", align_corners=False)
        if self.presence is not None:
            feat = torch.cat([cls, p32.mean((2, 3))], 1)
            out["presence"] = self.presence(feat).squeeze(-1)
        out["_patch_tokens"] = patch_tok
        return out

    @torch.no_grad()
    def teacher_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Patch tokens of the backbone with adapters disabled (for Gram anchoring)."""
        _, _, tok = self.bb(x, None, lora=False)
        return tok


def build_model(**kw) -> SCOPECOD:
    return SCOPECOD(SCOPEConfig(**kw))
