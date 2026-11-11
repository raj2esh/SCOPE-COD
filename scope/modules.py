"""Novel building blocks of SCOPE-COD.

N1  FreqGate  : high-frequency image statistics -> per-layer, per-token gates for the LoRA branches
N2  CSSM      : Center-Surround Statistics Module (second-order discontinuity, cheap avg-pool maths)
N3  URR       : Uncertainty-Routed Refinement (sparse point head at 1/2 resolution)
plus a detail stream and a simple feature pyramid.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_gn(cin, cout, k=3, s=1, groups=8):
    g = groups if cout % groups == 0 else 1
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.GroupNorm(g, cout), nn.GELU())


# --------------------------------------------------------------------------------------
# N1: frequency gate
# --------------------------------------------------------------------------------------
class FreqGate(nn.Module):
    """Predict per-layer per-patch gates from Laplacian energy + local std at patch resolution.

    Output: (B, L, h*w) with value 2*sigmoid(z); initialised at exactly 1 (identity LoRA scale).
    """

    def __init__(self, n_layers: int, patch: int = 16, hidden: int = 32):
        super().__init__()
        self.patch = patch
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
        self.register_buffer("lap", lap, persistent=False)
        self.net = nn.Sequential(nn.Conv2d(3, hidden, 3, 1, 1), nn.GELU(), nn.Conv2d(hidden, n_layers, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def _stats(self, x):
        g = x.mean(1, keepdim=True)
        lap = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), self.lap).abs()
        p = self.patch
        e = F.avg_pool2d(lap, p)
        m = F.avg_pool2d(g, p)
        v = (F.avg_pool2d(g * g, p) - m * m).clamp_min(0).sqrt()
        # local-vs-global normalisation makes the statistic exposure-invariant
        e = e / (e.mean((2, 3), keepdim=True) + 1e-6)
        v = v / (v.mean((2, 3), keepdim=True) + 1e-6)
        return torch.cat([e.log1p(), v.log1p(), (m - m.mean((2, 3), keepdim=True))], 1)

    def forward(self, x):
        z = self.net(self._stats(x))
        return (2 * torch.sigmoid(z)).flatten(2)


# --------------------------------------------------------------------------------------
# N2: center-surround statistics module
# --------------------------------------------------------------------------------------
def _box_sum(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=True) * (k * k)


class CSSM(nn.Module):
    """Center-Surround Statistics Module.

    For every pixel and channel, compare the statistics (mean, variance) of a small centre window
    with those of the surrounding ring, using a Fisher/Bhattacharyya-style distance
        d = (mu_c - mu_r)^2 / (var_c + var_r + eps)  +  0.5*|log var_c - log var_r|
    at several radii. Camouflage works by matching first-order appearance; residual
    discontinuities live in second-order statistics, which this module exposes explicitly.
    Cost: a handful of average-pools -- no attention.
    """

    def __init__(self, c: int, c_red: int = 32, radii=((1, 3), (2, 5), (3, 8))):
        super().__init__()
        self.radii = radii
        self.red = nn.Conv2d(c, c_red, 1)
        self.mix = nn.Sequential(nn.Conv2d(c_red * len(radii), c, 1), nn.GroupNorm(8 if c % 8 == 0 else 1, c), nn.GELU())
        self.alpha = nn.Parameter(torch.zeros(1))  # residual strength, starts as identity

    def forward(self, f):
        x = self.red(f).float()
        ones = torch.ones_like(x[:, :1])
        outs = []
        for r_in, r_out in self.radii:
            k_in, k_out = 2 * r_in + 1, 2 * r_out + 1
            n_in, n_out = _box_sum(ones, k_in), _box_sum(ones, k_out)
            s_in, s_out = _box_sum(x, k_in), _box_sum(x, k_out)
            q_in, q_out = _box_sum(x * x, k_in), _box_sum(x * x, k_out)
            n_ring = (n_out - n_in).clamp_min(1.0)
            mu_c, mu_r = s_in / n_in, (s_out - s_in) / n_ring
            var_c = (q_in / n_in - mu_c ** 2).clamp_min(0)
            var_r = ((q_out - q_in) / n_ring - mu_r ** 2).clamp_min(0)
            d = (mu_c - mu_r) ** 2 / (var_c + var_r + 1e-4)
            d = d + 0.5 * (torch.log(var_c + 1e-4) - torch.log(var_r + 1e-4)).abs()
            outs.append(d)
        d = torch.cat(outs, 1).to(f.dtype)
        return f + self.alpha * self.mix(d)


# --------------------------------------------------------------------------------------
# Detail stream + simple feature pyramid
# --------------------------------------------------------------------------------------
class DetailStream(nn.Module):
    def __init__(self, c2=32, c4=64, c8=96):
        super().__init__()
        self.s2 = nn.Sequential(conv_gn(3, c2, 3, 2), conv_gn(c2, c2, 3, 1))
        self.s4 = nn.Sequential(conv_gn(c2, c4, 3, 2), conv_gn(c4, c4, 3, 1))
        self.s8 = nn.Sequential(conv_gn(c4, c8, 3, 2), conv_gn(c8, c8, 3, 1))

    def forward(self, x):
        f2 = self.s2(x)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        return f2, f4, f8


class SimplePyramid(nn.Module):
    """ViT 1/16 multi-layer features -> {1/4, 1/8, 1/16, 1/32} pyramid with width C."""

    def __init__(self, dim: int, n_in: int, c: int):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(dim * n_in, c, 1, bias=False), nn.GroupNorm(8, c), nn.GELU(), conv_gn(c, c))
        self.up8 = nn.Sequential(nn.ConvTranspose2d(c, c, 2, 2), nn.GroupNorm(8, c), nn.GELU())
        self.up4 = nn.Sequential(nn.ConvTranspose2d(c, c, 2, 2), nn.GroupNorm(8, c), nn.GELU())
        self.down32 = conv_gn(c, c, 3, 2)

    def forward(self, maps):
        f16 = self.fuse(torch.cat(maps, 1))
        f8 = self.up8(f16)
        f4 = self.up4(f8)
        f32 = self.down32(f16)
        return f4, f8, f16, f32


# --------------------------------------------------------------------------------------
# N3: uncertainty-routed refinement
# --------------------------------------------------------------------------------------
class URR(nn.Module):
    """Refine only the K most uncertain pixels at 1/2 resolution (PointRend-style but driven by
    the *calibrated* logit margin and fed with the high-res detail stream)."""

    def __init__(self, c_dec: int, c_detail: int, hidden: int = 64, ratio: float = 0.12, iters: int = 2,
                 rand_frac: float = 0.25):
        super().__init__()
        self.ratio, self.iters, self.rand_frac = ratio, iters, rand_frac
        self.mlp = nn.Sequential(nn.Linear(c_dec + c_detail + 1, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, logit4: torch.Tensor, dec4: torch.Tensor, detail2: torch.Tensor):
        B, _, H2, W2 = detail2.shape
        logit = F.interpolate(logit4, size=(H2, W2), mode="bilinear", align_corners=False)
        dec = F.interpolate(dec4, size=(H2, W2), mode="bilinear", align_corners=False)
        feat = torch.cat([dec, detail2], 1).flatten(2).transpose(1, 2)  # (B, HW, C)
        K = max(1, int(self.ratio * H2 * W2))
        for _ in range(self.iters):
            flat = logit.flatten(1)  # (B, HW)
            if self.training and self.rand_frac > 0:
                k_u = int(K * (1 - self.rand_frac))
                idx_u = (-flat.detach().abs()).topk(k_u, dim=1).indices
                idx_r = torch.randint(0, flat.shape[1], (B, K - k_u), device=flat.device)
                idx = torch.cat([idx_u, idx_r], 1)
            else:
                idx = (-flat.detach().abs()).topk(K, dim=1).indices
            pf = torch.gather(feat, 1, idx.unsqueeze(-1).expand(-1, -1, feat.shape[-1]))
            base = torch.gather(flat, 1, idx)
            delta = self.mlp(torch.cat([pf, base.unsqueeze(-1)], -1)).squeeze(-1)
            flat = flat.scatter(1, idx, base + delta)
            logit = flat.view(B, 1, H2, W2)
        return logit
