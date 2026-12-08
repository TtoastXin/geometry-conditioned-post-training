"""Pretrained ADM backbone as a canonical x0-denoiser, and the precision helpers used in training.

    x_native = q / sqrt(1 + sigma^2),  t_native = t(sigma),  x0_hat = q - sigma UNet([x_native, side], t_native)[:, :3]
Side channels are extra first-layer input channels with zero-initialized weights, so at initialization the model
equals the pretrained denoiser. The learned-variance outputs are not used.
"""
import contextlib
import types

import torch
import torch.nn as nn

from ..third_party.adm import load_adm_unet
from ..third_party.adm.unet import AttentionBlock


def expand_first_conv(unet, n_side):
    """Append n_side zero-initialised input channels to the first conv (in place).

    A UNet that already has 3 + n_side input channels is returned unchanged."""
    old = unet.input_blocks[0][0]
    if n_side == 0 or old.in_channels == 3 + n_side:
        return unet
    assert isinstance(old, nn.Conv2d) and old.in_channels == 3
    new = nn.Conv2d(3 + n_side, old.out_channels, old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    unet.input_blocks[0][0] = new.to(old.weight.device, old.weight.dtype)
    unet.in_channels = 3 + n_side
    return unet


class CanonicalDenoiser(nn.Module):
    """The pretrained UNet with n_side zero-initialised side input channels and its VP schedule.

    Subclasses define forward (gcpt.models.geometry_branch)."""

    def __init__(self, unet, schedule, n_side=0):
        super().__init__()
        self.unet = expand_first_conv(unet, n_side)
        self.schedule = schedule
        self.n_side = n_side

    def native_timestep(self, sigma, t_native=None):
        if t_native is not None:
            return t_native.to(sigma.device, torch.float32)
        return self.schedule.t_of_sigma(sigma).to(sigma.device, torch.float32)


def build_backbone(ckpt, schedule):
    """Pretrained 3-channel checkpoint with the first convolution widened to 6 channels (zero weights on the 3 side
    channels): at initialization the function is the pretrained unconditional denoiser of the primary query."""
    return CanonicalDenoiser(load_adm_unet(ckpt), schedule, n_side=3)


def set_attention_checkpoint(model, flag):
    n = 0
    for m in model.modules():
        if isinstance(m, AttentionBlock):
            m.attn_checkpoint = flag
            n += 1
    return n


def set_fp32_head(unet):
    """Run the ADM output head (GroupNorm, SiLU, 3x3 conv) in float32 outside autocast (same parameters/state)."""
    head = unet.out

    def forward(self, h):
        with torch.autocast(device_type="cuda", enabled=False):
            h = h.float()
            for layer in self:
                h = layer(h)
            return h
    head.forward = types.MethodType(forward, head)


def fp32_linears(model):
    """Run every torch.nn.Linear of the model in float32 outside autocast (parameters / state-dict keys unchanged).

    Used for ADM under fp16 autocast. The trained checkpoints were produced with this setting, so it is part of the
    training recipe (it also avoided slow small-M fp16 GEMMs of the time-embedding layers on AMD MI300A)."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            def forward(self, x):
                with torch.autocast(device_type="cuda", enabled=False):
                    return nn.functional.linear(x.float(), self.weight, self.bias)
            m.forward = types.MethodType(forward, m)
            n += 1
    return n


def autocast(precision):
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    return torch.autocast(device_type="cuda", dtype=dtype)
