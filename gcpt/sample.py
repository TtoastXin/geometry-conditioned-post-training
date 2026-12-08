"""DDPM ancestral sampling on K evenly spaced timesteps of the pretrained schedule.

At every step the canonical state z_t = x_t / sqrt(abar_t) and y give the EPS query, the model returns x0_hat (clamped
to [-1, 1]) and x_t is updated with the DDPM posterior. The noise of a batch comes from
gcpt.data.stream_generator(seed, batch_start, 1), so a result depends only on the seed, the batches and the model.
"""
import math

import numpy as np
import torch


def respaced(sched, K):
    ts = np.unique(np.round(np.linspace(0, sched.num_steps - 1, K)).astype(int))
    return ts[::-1].copy()  # descending


def ancestral(method, y, sched, K, gen, clip=True, shape=None):
    """Ancestral update with method(z, y, sigma, t_native) -> dict(x0=...); shape is the image shape when it differs
    from the measurement shape (SR), default y.shape."""
    dev = y.device
    B = y.shape[0]
    ts = respaced(sched, K)
    abar = sched.alphas_cumprod
    x = torch.randn(y.shape if shape is None else shape, generator=gen, device=dev, dtype=torch.float64)
    xh = None
    for i, t in enumerate(ts):
        a_t = abar[t]
        a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else 1.0
        sig = torch.full((B,), math.sqrt((1 - a_t) / a_t), device=dev, dtype=torch.float64)
        z = (x / math.sqrt(a_t)).float()
        tt = torch.full((B,), int(t), device=dev, dtype=torch.long)
        out = method(z, y, sig, t_native=tt)
        raw = out["x0"].double()
        xh = raw.clamp(-1, 1) if clip else raw
        if i + 1 == len(ts):
            break
        alpha = a_t / a_prev
        beta = 1 - alpha
        c1 = math.sqrt(a_prev) * beta / (1 - a_t)
        c2 = math.sqrt(alpha) * (1 - a_prev) / (1 - a_t)
        var = beta * (1 - a_prev) / (1 - a_t)
        x = c1 * xh + c2 * x + math.sqrt(var) * torch.randn(x.shape, generator=gen, device=dev, dtype=torch.float64)
    return xh.float()


def ddpm(method, y, sched, K, gen, shape):
    if K > 1:
        return ancestral(method, y, sched, K, gen, clip=True, shape=shape)
    x = torch.randn(shape, generator=gen, device=y.device, dtype=torch.float64)
    t = sched.num_steps - 1
    a_t = sched.alphas_cumprod[t]
    sig = torch.full((shape[0],), math.sqrt((1 - a_t) / a_t), device=y.device, dtype=torch.float64)
    tt = torch.full((shape[0],), t, device=y.device, dtype=torch.long)
    return method((x / math.sqrt(a_t)).float(), y, sig, t_native=tt)["x0"].clamp(-1, 1)


class Method(torch.nn.Module):
    """method(z, y, sigma, t_native) -> dict(x0) for the sampler on the current batch frontend `fe` and geometry `geo`
    (set by the caller per batch)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.fe = self.geo = None
        self.calls = 0

    def forward(self, z, y, sigma, t_native=None):
        q, side = self.fe.inputs(z, y, sigma)
        self.calls += 1
        x0 = self.model(q.float(), sigma, side.float(), geo=self.geo)
        return dict(x0=x0, base=q)
