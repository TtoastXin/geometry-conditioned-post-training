"""Per-image metrics: PSNR and SSIM (scikit-image, Gaussian window) on [0, 1], LPIPS (AlexNet) on [-1, 1], and
finite = 1 if the restoration has only finite values. Restorations are clamped to [-1, 1] and non-finite values are
set to 0 before the metrics.
"""
import numpy as np
import torch


def psnr(x, ref):
    mse = (((x + 1) / 2 - (ref + 1) / 2) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return -10 * torch.log10(mse)


def ssim_skimage(x, ref):
    from skimage.metrics import structural_similarity
    a = ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).double().cpu().numpy()
    b = ((ref + 1) / 2).permute(0, 2, 3, 1).double().cpu().numpy()
    return torch.tensor([structural_similarity(a[i], b[i], data_range=1.0, channel_axis=-1,
                                               gaussian_weights=True, sigma=1.5,
                                               use_sample_covariance=False) for i in range(len(a))])


class Evaluator:
    """PSNR, SSIM, LPIPS and finiteness of a batch of restorations (every operator family)."""

    def __init__(self, device="cuda"):
        import lpips
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, x, x0):
        x = x.to(x0.device).float()
        finite = torch.isfinite(x).flatten(1).all(1)
        x = torch.nan_to_num(x, nan=0.0).clamp(-1, 1)
        m = dict(psnr=psnr(x, x0).cpu(), ssim=ssim_skimage(x, x0), lpips=self.lp(x, x0).view(-1).cpu(),
                 finite=finite.double().cpu())
        return {k: v.double() for k, v in m.items()}


def summarize(recs):
    keys = [k for k in recs[0] if k not in ("image_id",)]
    return {k: float(np.nanmean([r[k] for r in recs])) for k in keys}
