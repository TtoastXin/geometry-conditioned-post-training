"""Mode head: the mean m and variance v of u^T x0 for every geometry mode u (gcpt.modes).

The head reads detached decoder features projected on the pattern of u and scalar summaries of the query, the backbone
output and the operator along u, so it sends no gradient into the backbone. The Gaussian-reference variance
vG = 1 / (1 / u^T P u + 1 / (sigma^2 u^T Gamma u)) sets its scale. The last layer is zero-initialized, so m = u^T F and
v = vG at initialization. Loss:
    L = (u^T x0 - m)^2 / v + log v,
with log v clamped to log vG + [-LV_CLAMP, log V_UP].
"""
import math

import torch
import torch.nn as nn

from ..modes import FAMILY_ID, KINDS

FEAT_CH = 128
LV_CLAMP = 30.0
V_UP = 4.0                            # v <= V_UP vG (vG <= sigma^2 u^T Gamma u)
N_SCALAR = 12 + len(FAMILY_ID) + 3 + len(KINDS)
N_GATE = 2                            # mean gates on the candidate estimates (measured context, u^T q)
CTX_PX = 8.0


class FeatureTap:
    """Captures the decoder features h (input of unet.out) of the last forward of the geometry denoiser."""

    def __init__(self, model):
        self.h = None
        self.enabled = True
        self.handle = model.unet.out.register_forward_pre_hook(self._hook)

    def _hook(self, module, inp):
        if self.enabled:
            self.h = inp[0]

    def take(self):
        h, self.h = self.h, None
        return h


def mode_features(h, modes, rows):
    """(a, b) [N, C] float32: projections of h[rows] on the modes' spatial patterns s and s^2, with one batched GEMM
    over a zero-padded [B, 2 m_max, HW] pattern block."""
    B, C = h.shape[0], h.shape[1]
    hw = h.shape[2] * h.shape[3]
    N = len(rows)
    s = modes.s[:, 0].float().reshape(N, hw)
    rows = rows.to(h.device)
    order = torch.argsort(rows, stable=True)
    r_sorted = rows[order]
    counts = torch.bincount(r_sorted, minlength=B)
    mmax = int(counts.max())
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(N, device=h.device) - start[r_sorted]
    S = torch.zeros(B, 2 * mmax, hw, device=h.device, dtype=torch.float32)
    so = s[order]
    S[r_sorted, pos] = so
    S[r_sorted, mmax + pos] = so.pow(2)
    out = torch.bmm(S, h.float().reshape(B, C, hw).transpose(1, 2))     # [B, 2 m_max, C]
    a = torch.empty(N, C, device=h.device, dtype=torch.float32)
    b = torch.empty_like(a)
    a[order] = out[r_sorted, pos]
    b[order] = out[r_sorted, mmax + pos]
    return a, b


def gauss_scale(modes):
    """vG = 1 / (1 / u^T P u + 1 / (sigma^2 u^T Gamma u)) (float64)."""
    return 1.0 / (1.0 / modes.uPu.clamp_min(1e-12) + 1.0 / (modes.sigma ** 2 * modes.uGu).clamp_min(1e-12))


class ModeHead(nn.Module):
    def __init__(self, feat_ch=FEAT_CH, width=256, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.norm = nn.LayerNorm(2 * feat_ch)
            self.net = nn.Sequential(nn.Linear(2 * feat_ch + N_SCALAR, width), nn.SiLU(), nn.Linear(width, width),
                                     nn.SiLU(), nn.Linear(width, 2 + N_GATE))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def scalars(self, modes, uq, uF, vG, extra):
        sg = vG.sqrt()
        fam = torch.zeros(len(modes), len(FAMILY_ID), device=uq.device, dtype=torch.float64)
        fam[:, FAMILY_ID[modes.family]] = 1.0
        ch = nn.functional.one_hot(modes.ch, 3).double()
        kd = nn.functional.one_hot(modes.kind, len(KINDS)).double()
        sy = torch.full_like(uq, math.log(modes.sigma_y))
        uGq, uGF, ctx, wm = extra
        sp = modes.uPu.clamp_min(1e-12).sqrt()
        # candidate estimates enter relative to the network's own mode mean (O(1) in units of sqrt(vG) at every sigma);
        # absolute values only in prior units; asinh compresses the tails instead of a hard clamp
        cols = [uF / sp, (uq - uF) / sg, (ctx - uF) / sg, (uGq - uGF) / sg, ((uq - uGq) - (uF - uGF)) / sg,
                (ctx - uq) / sg, modes.uGu.log(), modes.sigma.log(), sy, modes.uPu.clamp_min(1e-12).log(), vG.log(), wm]
        return torch.cat([torch.asinh(torch.stack(cols, dim=1)), fam, ch, kd], dim=1).float()

    def forward(self, h, modes, rows, q, F):
        """(m, log v) float64 [N] for modes of images rows; h decoder features, q / F the query / output images of the
        same rows (any dtype; detached here)."""
        with torch.autocast(device_type="cuda", enabled=False):
            a, b = mode_features(h.detach(), modes, rows)
            qr, Fr = q.detach()[rows], F.detach()[rows]
            uq, uF = modes.proj(qr), modes.proj(Fr)
            vG = gauss_scale(modes)
            geo = geometry_inputs(modes, qr, Fr)
            x = torch.cat([self.norm(torch.cat([a, b], dim=1)), self.scalars(modes, uq, uF, vG, geo)], dim=1)
            o = self.net(x).double()
            cand = torch.stack([geo[2], uq], dim=1)                    # measured-context estimate, the query itself
            m = uF + (o[:, 2:2 + N_GATE] * (cand - uF.unsqueeze(1))).sum(dim=1) + vG.sqrt() * o[:, 0]
            lv = vG.log() + o[:, 1].clamp(-LV_CLAMP, math.log(V_UP))
        return m, lv


def _blur_kernel(n, px, device):
    f = torch.fft.fftfreq(n, device=device, dtype=torch.float64)
    return torch.exp(-2 * (math.pi * px) ** 2 * (f.view(-1, 1) ** 2 + f.view(1, -1) ** 2))


def geometry_inputs(modes, qr, Fr):
    """(u^T Gamma q, u^T Gamma F, u^T (mu 1), measured weight) [N] float64 for images qr / Fr aligned with the modes."""
    idx = torch.arange(len(modes), device=qr.device)
    gs = modes.gs[:, 0]
    qc = qr.double()[idx, modes.ch]
    Fc = Fr.double()[idx, modes.ch]
    uGq = (gs * qc).sum(dim=(1, 2))
    uGF = (gs * Fc).sum(dim=(1, 2))
    n = qc.shape[-1]
    w = torch.fft.ifft2(torch.fft.fft2(modes.s[:, 0].abs()) * _blur_kernel(n, CTX_PX, qc.device)).real.clamp_min(0)
    meas = w * (1.0 - modes.gd[:, 0])
    wsum = meas.sum(dim=(1, 2))
    mu = (meas * qc).sum(dim=(1, 2)) / wsum.clamp_min(1e-12)
    ctx = mu * modes.s[:, 0].sum(dim=(1, 2))
    wm = wsum / w.sum(dim=(1, 2)).clamp_min(1e-12)
    return uGq, uGF, ctx, wm


def nll(m, lv, target):
    return (target - m).pow(2) * torch.exp(-lv) + lv
