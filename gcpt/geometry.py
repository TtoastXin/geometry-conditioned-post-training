"""Per-image EPS covariance actions of the five operator families and the centred reference spectrum.

For known A, R = sigma_y^2 I and noise level sigma (s = sigma^-2):
    Sigma = (s I + A^T R^-1 A)^-1,  Gamma = Sigma / sigma^2 = (I + sigma^2 A^T R^-1 A)^-1 (eigenvalues in (0, 1]),
    sbar^2 = tr Sigma / d (per image).
Eigenbases: DFT for circulant blur, V (x) V row space + null space for the Resizer SR (thin SVD R = U S V^T of the 1D
Resizer), pixels for noisy masks. All arithmetic is float64.
"""
import os
from pathlib import Path

import numpy as np
import torch

from .operators import MaskFrontend, _s

FAMILIES = ("motion", "gauss", "sr", "inpaint_random", "inpaint_box")


def family_of_cfg(cfg):
    """Operator family of a configuration (None outside the five families)."""
    if cfg["kind"] == "noisy_mask_iid":
        return cfg.get("family")
    if cfg["kind"] == "sr":
        return "sr"
    if cfg["kind"] == "linear":
        return {"motion": "motion", "gaussian": "gauss"}.get(cfg["operator"]["type"])
    return None


def centered_reference(device, n=2048, path=None, data=None, source="ffhq"):
    """Centred reference of n training images in [-1, 1]: the mean image m and the spectrum P = E|DFT(x - m)|^2
    (orthonormal DFT), both [1, 3, H, W]. The images are evenly spaced over the FFHQ training images or the ImageNet
    training array. The result is cached at `path` and computed from the image array `data` if there is no cache."""
    assert source in ("ffhq", "in")
    p = Path(path)
    if p.exists():
        d = torch.load(p, map_location=device, weights_only=True)
        assert int(d["n"]) == n, f"{p} was computed from {int(d['n'])} images, not {n}"
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}
    arr = np.load(data, mmap_mode="r")
    if source == "ffhq":
        from .data import split_ids
        ids = split_ids("adaptation")
    else:
        ids = np.arange(arr.shape[0])
    rows = ids[np.linspace(0, len(ids) - 1, n).astype(int)]

    def batches():
        for i in range(0, n, 64):
            x = torch.from_numpy(np.ascontiguousarray(arr[rows[i:i + 64]])).permute(0, 3, 1, 2).to(device)
            yield x.double() / 127.5 - 1.0
    m = sum(x.sum(0) for x in batches()) / n
    P = sum(torch.fft.fft2(x - m, norm="ortho").abs().pow(2).sum(0) for x in batches()) / n
    d = dict(m=m.unsqueeze(0).cpu(), P=P.unsqueeze(0).cpu(), n=torch.tensor(n))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    torch.save(d, tmp)
    os.replace(tmp, p)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}


class OperatorGeometry:
    """Gamma actions of one frontend `fe` (gcpt.operators.Frontend for blur / SR, or MaskFrontend)."""

    def __init__(self, fe, name=None):
        self.fe = fe
        if isinstance(fe, MaskFrontend):
            self.kind = "mask"
        else:
            self.kind = {"linear": "blur", "sr": "sr"}[fe.kind]
        self.sigma_y = float(fe.sigma_y)
        self.name = name or getattr(fe, "name", None) or fe.task.name

    def _blur_prec(self, sigma):
        return _s(sigma) + self.fe.task.op.H2 / self.sigma_y ** 2                    # [B,1,H,W] (DFT)

    def _sr_ratio(self, sigma):
        op = self.fe.task.op
        s = _s(sigma)
        return s / (s + op.kappa(self.sigma_y))                                      # [B,1,m,m] row-space Gamma

    def _mask_gamma(self, sigma):
        s = _s(sigma)
        return s / (s + self.fe.mask.double() / self.sigma_y ** 2)                  # [B,1,H,W] pixel Gamma

    def gamma_mul(self, x, sigma, p=1.0):
        """Gamma^p x."""
        x = x.double()
        if self.kind == "blur":
            g = (_s(sigma) / self._blur_prec(sigma)) ** p
            return torch.fft.ifft2(torch.fft.fft2(x) * g).real
        if self.kind == "sr":
            op = self.fe.task.op
            return x + op.from_coef((self._sr_ratio(sigma) ** p - 1.0) * op.coef(x))
        return x * self._mask_gamma(sigma) ** p

    def sbar2(self, sigma, n_pixels=None):
        """tr Sigma / d per image [B] (channel-shared operators)."""
        s2 = sigma.double() ** 2
        if self.kind == "blur":
            return s2 * (_s(sigma) / self._blur_prec(sigma)).mean(dim=(1, 2, 3))
        if self.kind == "sr":
            op = self.fe.task.op
            r = self._sr_ratio(sigma)
            frac = (1.0 - r).sum(dim=(1, 2, 3)) / op.n ** 2
            return s2 * (1.0 - frac)
        return s2 * self._mask_gamma(sigma).mean(dim=(1, 2, 3))


class Geometry:
    """Geometry of one batch: the operator's Gamma actions and its family."""

    def __init__(self, fe, family):
        self.op = fe if isinstance(fe, OperatorGeometry) else OperatorGeometry(fe)
        self.family = family
        self.sigma_y = float(self.op.sigma_y)

    def gamma(self, x, sigma, p=1.0):
        return self.op.gamma_mul(x, sigma, p)

    def sbar2(self, sigma):
        return self.op.sbar2(sigma)

    def gamma_diag(self, sigma):
        """Exact pixel-basis diagonal of Gamma ([B, 1, H, W], values in (0, 1]; channel-shared operators): masks the
        per-pixel Gamma; circulant blur the constant tr Gamma / d; SR 1 + sum_ij V_pi^2 (r_ij - 1) V_qj^2 from the
        separable row-space eigenvalues r (V the thin right singular vectors of the 1D Resizer)."""
        op = self.op
        if op.kind == "mask":
            return op._mask_gamma(sigma)
        if op.kind == "blur":
            g = _s(sigma) / op._blur_prec(sigma)
            return g.mean(dim=(2, 3), keepdim=True).expand(-1, 1, *g.shape[-2:])
        o = op.fe.task.op
        v2 = o.V.double().pow(2)                                                        # [n, m]
        return (1.0 + torch.einsum("pi,bij,qj->bpq", v2, op._sr_ratio(sigma)[:, 0] - 1.0, v2)).unsqueeze(1)
