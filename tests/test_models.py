"""The fused prediction and the release checkpoint format on a small backbone (CPU)."""
import torch

from gcpt import operators as O
from gcpt.checkpoint import build_model, load_checkpoint, save_checkpoint
from gcpt.geometry import Geometry
from gcpt.models.backbone import CanonicalDenoiser
from gcpt.models.fused import ModeFusedModel
from gcpt.models.geometry_branch import GeometryDenoiser
from gcpt.schedule import VPSchedule
from gcpt.third_party.adm.unet import UNetModel

N = 256
SMALL = dict(image_size=N, model_channels=32, num_res_blocks=1, channel_mult=(1, 1, 2, 2, 4, 4),
             attention_resolutions=(16,), num_heads=4, num_head_channels=32, num_heads_upsample=-1,
             use_scale_shift_norm=True, dropout=0.0, resblock_updown=True, use_fp16=False, use_new_attention_order=False)


def _small_model(seed=0):
    torch.manual_seed(seed)
    unet = UNetModel(in_channels=3, out_channels=6, **SMALL)
    base = GeometryDenoiser(CanonicalDenoiser(unet, VPSchedule(), n_side=3), with_branch=True)
    return ModeFusedModel(base, torch.ones(1, 3, N, N, dtype=torch.float64)).eval()


def _batch():
    obs, _ = O.box_masks(torch.Generator().manual_seed(5), 1, N, "cpu", 60, 100)
    fe = O.MaskFrontend(obs, sigma_y=0.05)
    g = torch.Generator().manual_seed(6)
    x0 = torch.rand(1, 3, N, N, generator=g) * 2 - 1
    sigma = torch.tensor([1.5], dtype=torch.float64)
    z = x0 + 1.5 * torch.randn(x0.shape, generator=g)
    y = fe.simulate(x0, torch.randn(x0.shape, generator=g))
    q, side = fe.inputs(z, y, sigma)
    return q.float(), sigma, side.float(), Geometry(fe, "inpaint_box")


def test_fusion_identity():
    model = _small_model()
    with torch.no_grad():                    # a non-zero head: u^T F_E = m on the modes, F_E = F off span(U)
        model.head.net[-1].weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(7))
    q, sigma, side, geo = _batch()
    with torch.no_grad():
        FE = model(q, sigma, side, geo=geo)
        md, m = model.last
        F = model.base(q, sigma, side, geo=geo)
    assert torch.allclose(md.proj_img(FE), m, atol=1e-4)
    resid = (FE.double() - F.double())
    resid_proj = torch.zeros_like(resid)
    resid_proj.index_put_((md.img, md.ch), md.proj_img(resid).view(-1, 1, 1) * md.s[:, 0], accumulate=True)
    assert torch.allclose(resid, resid_proj, atol=1e-5)


def test_zero_head_is_the_backbone():
    model = _small_model()
    q, sigma, side, geo = _batch()
    with torch.no_grad():
        assert torch.allclose(model(q, sigma, side, geo=geo), model.base(q, sigma, side, geo=geo), atol=1e-6)


def test_checkpoint_round_trip(tmp_path):
    meta = dict(method="eps_ft", model_channels=128)
    model = build_model(meta)
    sd = model.state_dict()
    p = tmp_path / "c.pt"
    save_checkpoint(p, "eps_ft", "ffhq", 128, sd, exposure_kimg=1.0)
    loaded, m = load_checkpoint(p, "cpu")
    assert m["method"] == "eps_ft" and m["domain"] == "ffhq"
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in sd.items())
