"""Released checkpoints: EMA weights and the metadata needed to rebuild the model.

A checkpoint is a dict saved with torch.save:
  format          "gcpt-checkpoint-v1"
  method          "ours" or "eps_ft" (EPS fine-tuning)
  domain          "ffhq" or "imagenet"
  model_channels  128 (FFHQ) or 256 (ImageNet), selects the ADM architecture
  init_seed, head_seed  initialization seeds of the geometry branch and the mode head
  exposure_kimg   training images seen, in thousands
  state_dict      EMA weights
  reference       centred reference mean "m" and spectrum "P" of the domain (method "ours")
The pretrained prior is not needed to load a checkpoint.
"""
import torch

from .models.backbone import CanonicalDenoiser
from .models.fused import ModeFusedModel
from .models.geometry_branch import GeometryDenoiser
from .schedule import VPSchedule
from .third_party.adm import ARCHS
from .third_party.adm.unet import UNetModel

FORMAT = "gcpt-checkpoint-v1"
METHODS = ("ours", "eps_ft")


def build_model(meta, schedule=None):
    """Untrained model of the checkpoint's method and architecture (weights are loaded by load_checkpoint)."""
    assert meta["method"] in METHODS, meta["method"]
    sched = schedule or VPSchedule()
    unet = UNetModel(in_channels=3, out_channels=6, **ARCHS[int(meta["model_channels"])])
    base = GeometryDenoiser(CanonicalDenoiser(unet, sched, n_side=3), with_branch=meta["method"] == "ours",
                            init_seed=int(meta.get("init_seed", 0)))
    if meta["method"] == "ours":
        return ModeFusedModel(base, meta["reference"]["P"].double(), head_seed=int(meta.get("head_seed", 0)))
    return base


def load_checkpoint(path, device="cuda"):
    """(model in eval mode on device, metadata dict without the state dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck.get("format") == FORMAT, f"{path}: not a {FORMAT} file"
    model = build_model(ck)
    model.load_state_dict(ck["state_dict"], strict=True)
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model.to(device).eval(), meta


def save_checkpoint(path, method, domain, model_channels, state_dict, reference=None, init_seed=0, head_seed=0,
                    exposure_kimg=None):
    assert method in METHODS and domain in ("ffhq", "imagenet")
    assert method == "eps_ft" or reference is not None, "method 'ours' needs the centred reference"
    ck = dict(format=FORMAT, method=method, domain=domain, model_channels=int(model_channels),
              init_seed=int(init_seed), head_seed=int(head_seed), exposure_kimg=exposure_kimg,
              state_dict={k: v.detach().cpu().contiguous() for k, v in state_dict.items()},
              reference=None if reference is None else {k: reference[k].detach().cpu().double() for k in ("m", "P")})
    torch.save(ck, path)
    return ck
