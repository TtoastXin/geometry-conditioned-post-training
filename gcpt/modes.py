"""Geometry modes: unit-norm image directions u chosen from the operator alone, never from the image.

A mode is u = s (x) e_c, a spatial pattern s with ||s|| = 1 in one colour channel c. Patterns per family:
  inpaint_random  the global mean and the missing-minus-observed contrast
  inpaint_box     the hole mean and low-order 2D DCT-II functions on the hole (DCT_ORDERS)
  motion          Fourier modes at the frequencies with the largest Gaussian-reference posterior variance
                  Pbar(k) / (1 + Pbar(k) |H(k)|^2 / sigma_y^2), that is, large prior variance and weak measurement
  gauss, sr       none
deterministic_modes builds the mode set of a batch for the fused model.
"""
import math
from dataclasses import dataclass

import torch

FAMILIES_WITH_MODES = ("inpaint_random", "inpaint_box", "motion")
KINDS = ("dc", "contrast", "hole_mean", "hole_dct", "fourier")
FAMILY_ID = {f: i for i, f in enumerate(FAMILIES_WITH_MODES)}
DCT_ORDERS = ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0))
TOP_K = 8


@dataclass
class Modes:
    img: torch.Tensor        # [N] long, row in the (micro-)batch
    ch: torch.Tensor         # [N] long, colour channel
    kind: torch.Tensor       # [N] long, index into KINDS
    s: torch.Tensor          # [N, 1, H, W] float64, unit-norm spatial pattern
    gs: torch.Tensor         # [N, 1, H, W] float64, Gamma s (the spatial part of Gamma u)
    uGu: torch.Tensor        # [N] float64, u^T Gamma u in (0, 1]
    uPu: torch.Tensor        # [N] float64, prior power of u under the centred reference (ortho DFT)
    sigma: torch.Tensor      # [N] float64, sigma_t of the mode's image
    family: str
    sigma_y: float
    gd: torch.Tensor = None  # [N, 1, H, W] float64, pixel diagonal of Gamma (masks exact; blur the constant tr Gamma / d)

    def __len__(self):
        return int(self.img.numel())

    def proj(self, x):
        """u^T x for images x [N, 3, H, W] (float64) aligned with the modes."""
        xc = x.double()[torch.arange(len(self), device=x.device), self.ch]
        return (xc * self.s[:, 0]).sum(dim=(1, 2))

    def proj_img(self, x):
        """u^T x for per-image arrays x [B, 3, H, W] (mode n reads image img[n])."""
        return (x.double()[self.img, self.ch] * self.s[:, 0]).sum(dim=(1, 2))

    def subset(self, sel):
        return Modes(self.img[sel], self.ch[sel], self.kind[sel], self.s[sel], self.gs[sel], self.uGu[sel],
                     self.uPu[sel], self.sigma[sel], self.family, self.sigma_y,
                     None if self.gd is None else self.gd[sel])


def _unit(s):
    return s / s.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()


def gamma_spatial(fe, family, s, img, sigma):
    """Gamma s for spatial patterns s [N, 1, H, W] of images img (rows of the mask frontend) at sigma [N]."""
    sinv = (sigma.double() ** -2).view(-1, 1, 1, 1)
    sy2 = float(fe.sigma_y) ** 2
    if family.startswith("inpaint"):
        m = fe.mask[img].double()
        return s * (sinv / (sinv + m / sy2))
    H2 = fe.task.op.H2.double().reshape(1, 1, *s.shape[-2:])
    g = sinv / (sinv + H2 / sy2)
    return torch.fft.ifft2(torch.fft.fft2(s) * g).real


def gamma_pixel_diag(fe, family, img, sigma, n=256):
    """Pixel diagonal of Gamma [N, 1, n, n] for images img at sigma [N] (masks exact, blur tr Gamma / d)."""
    sinv = (sigma.double() ** -2).view(-1, 1, 1, 1)
    sy2 = float(fe.sigma_y) ** 2
    if family.startswith("inpaint"):
        return sinv / (sinv + fe.mask[img].double() / sy2)
    H2 = fe.task.op.H2.double().reshape(1, 1, n, n)
    return (sinv / (sinv + H2 / sy2)).mean(dim=(2, 3), keepdim=True).expand(-1, 1, n, n)


def prior_power(s, ch, P):
    """u^T P u for the stationary centred reference P [1, 3, H, W] (ortho DFT power)."""
    f = torch.fft.fft2(s[:, 0], norm="ortho").abs().pow(2)
    return (f * P[0, ch].double()).sum(dim=(1, 2))


def motion_candidates(H2, sigma_y, Pbar, top_k=TOP_K):
    """Top-k half-plane frequencies (k1, k2) by Pbar / (1 + Pbar |H|^2 / sigma_y^2), DC and Nyquist excluded."""
    n = H2.shape[-1]
    score = Pbar / (1.0 + Pbar * H2.reshape(n, n).double() / sigma_y ** 2)
    k1 = torch.arange(n, device=H2.device).view(-1, 1).expand(n, n)
    k2 = torch.arange(n, device=H2.device).view(1, -1).expand(n, n)
    half = (k1 < n // 2) & ~((k1 == 0) & (k2 >= n // 2))     # one of each conjugate pair
    bad = (k1 == 0) & (k2 == 0) | (k1 == n // 2) | (k2 == n // 2)
    score = score.masked_fill(~half | bad, -1.0)
    idx = torch.topk(score.flatten(), top_k).indices
    return torch.stack([idx // n, idx % n], dim=1), score.flatten()[idx]


def fourier_pattern(k, phi, n):
    i = torch.arange(n, device=k.device, dtype=torch.float64).view(1, -1, 1)
    j = torch.arange(n, device=k.device, dtype=torch.float64).view(1, 1, -1)
    arg = 2 * math.pi * (k[:, 0].double().view(-1, 1, 1) * i + k[:, 1].double().view(-1, 1, 1) * j) / n + phi.view(-1, 1, 1)
    return _unit(torch.cos(arg)).unsqueeze(1)


def hole_box(mask_row):
    """(top, left, h, w) of the missing rectangle of a box mask [1, H, W] (bool, True = observed)."""
    miss = ~mask_row[0]
    rows = torch.nonzero(miss.any(dim=1)).flatten()
    cols = torch.nonzero(miss.any(dim=0)).flatten()
    return int(rows[0]), int(cols[0]), int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1)


def dct_rect(top, left, h, w, k1, k2, n, device):
    a = torch.arange(h, device=device, dtype=torch.float64)
    b = torch.arange(w, device=device, dtype=torch.float64)
    ca = torch.cos(math.pi * k1 * (a + 0.5) / h)
    cb = torch.cos(math.pi * k2 * (b + 0.5) / w)
    s = torch.zeros(n, n, device=device, dtype=torch.float64)
    s[top:top + h, left:left + w] = ca.view(-1, 1) * cb.view(1, -1)
    return s / s.pow(2).sum().sqrt()


E_TOP_K = 4


def deterministic_modes(geo, sigma, P):
    """All modes of the batch (Modes, img = row in the batch) or None. geo: gcpt.geometry.Geometry of the batch."""
    fam = geo.family
    fe = geo.op.fe
    B = sigma.shape[0]
    dev = sigma.device
    n = 256
    S, kinds, imgs, chs = [], [], [], []

    def add(s, kind, b):
        for c in range(3):
            S.append(s)
            kinds.append(KINDS.index(kind))
            imgs.append(b)
            chs.append(c)

    if fam == "inpaint_random":
        for b in range(B):
            add(torch.full((n, n), 1.0 / n, device=dev, dtype=torch.float64), "dc", b)
            miss = (~fe.mask[b if fe.mask.shape[0] > 1 else 0, 0]).double()
            s = miss - miss.mean()
            add(s / s.pow(2).sum().sqrt().clamp_min(1e-12), "contrast", b)
    elif fam == "inpaint_box":
        for b in range(B):
            top, left, h, w = hole_box(fe.mask[b if fe.mask.shape[0] > 1 else 0])
            add(dct_rect(top, left, h, w, 0, 0, n, dev), "hole_mean", b)
            for k1, k2 in DCT_ORDERS:
                add(dct_rect(top, left, h, w, k1, k2, n, dev), "hole_dct", b)
    elif fam == "motion":
        Pbar = P[0].double().mean(dim=0)
        cand, _ = motion_candidates(fe.task.op.H2.to(dev), float(fe.sigma_y), Pbar, top_k=E_TOP_K)
        pats = []
        for phi in (0.0, -math.pi / 2):                       # cos and sin of each frequency
            pats.append(fourier_pattern(cand, torch.full((len(cand),), phi, device=dev, dtype=torch.float64), n)[:, 0])
        pats = torch.cat(pats)
        for b in range(B):
            for s in pats:
                add(s, "fourier", b)
    else:
        return None
    s = torch.stack(S).unsqueeze(1)
    img = torch.tensor(imgs, device=dev)
    ch = torch.tensor(chs, device=dev)
    sig = sigma.double()[img]
    midx = img if (fam.startswith("inpaint") and fe.mask.shape[0] > 1) else torch.zeros_like(img)
    gs = gamma_spatial(fe, fam, s, midx, sig)
    gd = gamma_pixel_diag(fe, fam, midx, sig)
    return Modes(img, ch, torch.tensor(kinds, device=dev), s, gs, (s * gs).sum(dim=(1, 2, 3)), prior_power(s, ch, P), sig,
                 fam, float(fe.sigma_y), gd)
