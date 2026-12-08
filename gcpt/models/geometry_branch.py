"""Geometry-conditioned denoiser: the pretrained backbone with the scalar EPS interface, the covariance-diagonal input
and, for the method, the geometry branch.

Scalar interface: x0_hat = q - sbar eps(q / sqrt(1 + sbar^2), t(sbar)) with sbar^2 = tr Sigma / d per image.
Covariance-diagonal input: diag(Gamma_t) of the current operator in GAMMA_DIAG_CH extra input channels with
zero-initialized weights.
Geometry branch: after the first 256 x 256 decoder block, h <- h + W_up Gamma(W_down h) with 1 x 1 convolutions
(C -> 8 -> C, W_up zero-initialized) and Gamma applied per channel in float64.
At initialization the model equals the pretrained denoiser with the scalar interface. EPS fine-tuning uses it without
the branch.
"""
import math

import torch
import torch.nn as nn

from .backbone import CanonicalDenoiser

GAMMA_DIAG_CH = 3                     # diag(Gamma_t) input channels (same map in each)


class GeometryBranch(nn.Module):
    def __init__(self, ch=8, feat_ch=128):
        super().__init__()
        self.down = nn.Conv2d(feat_ch, ch, 1)
        self.up = nn.Conv2d(ch, feat_ch, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)


class GeometryDenoiser(CanonicalDenoiser):
    """Backbone (gcpt.models.backbone.build_backbone) with the scalar interface, the covariance-diagonal input and,
    with_branch=True, the geometry branch; state-dict keys of the backbone part unchanged."""

    def __init__(self, base, with_branch, init_seed=0, branch_ch=8):
        super().__init__(base.unet, base.schedule, n_side=base.n_side)
        self.with_branch = bool(with_branch)
        self.init_seed = int(init_seed)
        self._ctx = None
        feat_ch = int(base.unet.model_channels)
        with torch.random.fork_rng(devices=[]):          # branch init independent of the (randomly seeded) global RNG
            torch.manual_seed(self.init_seed)
            if self.with_branch:
                self.branch = GeometryBranch(branch_ch, feat_ch=feat_ch)
        self._expand_input(GAMMA_DIAG_CH)
        if self.with_branch:
            self.unet.output_blocks[-2].register_forward_hook(self._branch_hook)

    def _expand_input(self, k):
        """Append k zero-initialised input channels to the first conv (after the 3 image and n_side side channels)."""
        old = self.unet.input_blocks[0][0]
        assert isinstance(old, nn.Conv2d) and old.in_channels == 3 + self.n_side, old
        new = nn.Conv2d(old.in_channels + k, old.out_channels, old.kernel_size, stride=old.stride, padding=old.padding,
                        bias=old.bias is not None)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :old.in_channels] = old.weight.to(new.weight.dtype)
            if old.bias is not None:
                new.bias.copy_(old.bias.to(new.bias.dtype))
        self.unet.input_blocks[0][0] = new.to(old.weight.device, old.weight.dtype)
        self.unet.in_channels = old.in_channels + k

    def describe(self):
        conv = self.unet.input_blocks[0][0]
        n_gamma_diag = conv.out_channels * GAMMA_DIAG_CH * math.prod(conv.kernel_size)
        return dict(with_branch=self.with_branch, init_seed=self.init_seed,
                    n_branch_params=sum(p.numel() for n, p in self.named_parameters() if not n.startswith("unet."))
                    + n_gamma_diag)

    # hooks --------------------------------------------------------------------------------
    def _branch_hook(self, module, inp, out):
        c = self._ctx
        if c is None:
            return out
        geo = c["geo"]
        with torch.autocast(device_type="cuda", enabled=False):
            d = self.branch.down(out.float())
            g = geo.gamma(d, c["sigma"]).float()
            r = self.branch.up(g)
            return out + r.to(out.dtype)

    # forward ------------------------------------------------------------------------------
    def _eps(self, q, s_net, side, t):
        scale = self.schedule.native_scale(s_net).view(-1, 1, 1, 1)
        x_in = (q.double() * scale).to(q.dtype)
        if self.n_side > 0:
            if side is None:
                side = torch.zeros(q.shape[0], self.n_side, *q.shape[2:], device=q.device, dtype=q.dtype)
            x_in = torch.cat([x_in, side.to(q.dtype)], dim=1)
        c = self._ctx
        g = c["geo"].gamma_diag(c["sigma"]).to(q.dtype)
        x_in = torch.cat([x_in, g.expand(q.shape[0], GAMMA_DIAG_CH, -1, -1)], dim=1)
        return self.unet(x_in, t)[:, :3], x_in[:, :3]

    def forward(self, q, sigma, side=None, geo=None):
        """q: EPS query [B,3,H,W] in canonical coordinates; sigma [B]; side [B,3,H,W]; geo: gcpt.geometry.Geometry of
        the batch."""
        assert geo is not None, "the geometry denoiser needs the batch geometry"
        sbar = geo.sbar2(sigma).sqrt()
        # the branch and the diagonal input use the true-sigma geometry inside the network evaluated at sbar
        self._ctx = dict(geo=geo, sigma=sigma)
        try:
            eps, _ = self._eps(q, sbar, side, self.native_timestep(sbar))
        finally:
            self._ctx = None
        x0 = q - sbar.to(q.dtype).view(-1, 1, 1, 1) * eps
        return x0
