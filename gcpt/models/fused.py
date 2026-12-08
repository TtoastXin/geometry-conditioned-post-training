"""Fused prediction of the method: the geometry denoiser F with the mode head.

  F_E(Q) = (I - U U^T) F(Q) + U m(Q)
over the orthonormal mode set U of the current operator (gcpt.modes.deterministic_modes), with m the mean output of
the mode head. The head's last layer is zero-initialized, so F_E = F at initialization. The backbone gets the
regression gradient outside span(U), the head inside it. Modes per image: 6 for random masks, 18 for box masks,
6 E_TOP_K for motion, none for Gaussian blur and SR.
"""
import torch
import torch.nn as nn

from ..modes import E_TOP_K, deterministic_modes
from .mode_head import FeatureTap, ModeHead


def feat_channels(base):
    """Width of the decoder features read by the heads (input of unet.out)."""
    return int(base.unet.model_channels)


class ModeFusedModel(nn.Module):
    """GeometryDenoiser + mode output head; same call signature as the denoiser (q, sigma, side, geo)."""

    def __init__(self, base, P, head_seed=0, chunk=256):
        super().__init__()
        self.base = base
        self.head = ModeHead(feat_ch=feat_channels(base), seed=head_seed)
        self.register_buffer("P", P.double().clone(), persistent=False)
        self.tap = FeatureTap(base)
        self.chunk = chunk
        self.last = None                                     # (modes, m) of the last call (diagnostics)
        self.last_uF = None

    def describe(self):
        d = dict(self.base.describe())
        d.update(e_top_k=E_TOP_K, head_params=sum(p.numel() for p in self.head.parameters()),
                 feat_ch=feat_channels(self.base))
        return d

    def forward(self, q, sigma, side=None, geo=None):
        F = self.base(q, sigma, side, geo=geo)
        h = self.tap.take()
        md = deterministic_modes(geo, sigma, self.P) if geo is not None else None
        if md is None or h is None:
            self.last = None
            self.last_uF = None
            return F
        ms, lvs = [], []
        for i in range(0, len(md), self.chunk):
            sub = md.subset(torch.arange(i, min(len(md), i + self.chunk), device=q.device))
            m, lv = self.head(h, sub, sub.img, q, F)
            ms.append(m)
            lvs.append(lv)
        m = torch.cat(ms)
        self.last_lv = torch.cat(lvs)
        uF = md.proj_img(F)
        d = m - uF                                            # gradient into F only through (I - U U^T)
        corr = torch.zeros(F.shape, device=F.device, dtype=torch.float64)
        corr.index_put_((md.img, md.ch), d.view(-1, 1, 1) * md.s[:, 0], accumulate=True)
        self.last = (md, m.detach())
        self.last_m = m
        self.last_uF = uF.detach()
        return (F.double() + corr).to(F.dtype)
