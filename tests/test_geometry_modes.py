"""Gamma actions, its pixel diagonal, the deterministic mode sets and the centred reference."""
import torch

from gcpt import operators as O
from gcpt.geometry import Geometry
from gcpt.modes import E_TOP_K, deterministic_modes

N = 256


def _blur_fe(sy=0.03):
    return O.blur_frontend(O.kernel_to_transfer(O.motion_kernel_local(31, 0.5, 7), N), sigma_y=sy)


def _box_fe(b=2, sy=0.05):
    obs, _ = O.box_masks(torch.Generator().manual_seed(3), b, N, "cpu", 40, 90)
    return O.MaskFrontend(obs, sigma_y=sy)


def _ortho(md, B):
    for b in range(B):
        sel = md.img == b
        S = md.s[sel][:, 0].reshape(int(sel.sum()), -1)
        ch = md.ch[sel]
        G = (S @ S.T) * (ch.view(-1, 1) == ch.view(1, -1))
        assert torch.allclose(G, torch.eye(len(S), dtype=G.dtype), atol=1e-10)


def test_gamma_diag_blur_and_mask():
    sigma = torch.tensor([0.5, 5.0], dtype=torch.float64)
    for fe in (_blur_fe(), _box_fe()):
        geo = Geometry(fe, "motion" if fe.kind != "mask" else "inpaint_box")
        d = geo.gamma_diag(sigma)
        for (i, j) in ((0, 0), (100, 37)):
            e = torch.zeros(2, 1, N, N, dtype=torch.float64)
            e[:, :, i, j] = 1.0
            ge = geo.gamma(e, sigma)
            if fe.kind == "mask":
                assert torch.allclose(ge[:, 0, i, j], d[:, 0, i, j])
            else:                             # circulant: every pixel has the same diagonal entry tr(Gamma) / d
                assert torch.allclose(ge[:, 0, i, j], d[:, 0, i, j], atol=1e-12)
        assert bool((d > 0).all() and (d <= 1).all())


def test_mode_sets_are_orthonormal_with_expected_sizes():
    P = torch.ones(1, 3, N, N, dtype=torch.float64)
    sigma = torch.tensor([0.3, 3.0], dtype=torch.float64)
    md = deterministic_modes(Geometry(_box_fe(), "inpaint_box"), sigma, P)
    assert len(md) == 2 * 18
    _ortho(md, 2)
    md = deterministic_modes(Geometry(_blur_fe(), "motion"), sigma, P)
    assert E_TOP_K == 4 and len(md) == 2 * 24      # 4 frequencies, cos and sin, 3 channels (the paper's mode set)
    _ortho(md, 2)
    obs = torch.rand(2, 1, N, N, generator=torch.Generator().manual_seed(4)) > 0.5
    md = deterministic_modes(Geometry(O.MaskFrontend(obs, 0.05), "inpaint_random"), sigma, P)
    assert len(md) == 2 * 6
    _ortho(md, 2)
    assert deterministic_modes(Geometry(_blur_fe(), "gauss"), sigma, P) is None


def test_centered_reference_is_computed_and_cached(tmp_path):
    import numpy as np
    import pytest
    from gcpt.geometry import centered_reference
    arr = (np.random.default_rng(0).random((8, 256, 256, 3)) * 255).astype(np.uint8)
    np.save(tmp_path / "x.npy", arr)
    p = tmp_path / "ref.pt"
    ref = centered_reference("cpu", n=4, path=p, data=tmp_path / "x.npy", source="in")
    x = torch.from_numpy(arr[[0, 2, 4, 7]]).permute(0, 3, 1, 2).double() / 127.5 - 1    # 4 evenly spaced rows
    assert torch.allclose(ref["m"][0], x.mean(0))
    assert torch.allclose(ref["P"][0], torch.fft.fft2(x - x.mean(0), norm="ortho").abs().pow(2).mean(0))
    assert torch.equal(centered_reference("cpu", n=4, path=p, source="in")["P"], ref["P"])
    with pytest.raises(AssertionError):
        centered_reference("cpu", n=16, path=p, source="in")
