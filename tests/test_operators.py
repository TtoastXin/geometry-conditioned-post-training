"""EPS queries, the training operator stream, the motion kernels and the evaluation specifications."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gcpt import operators as O

ROOT = Path(__file__).resolve().parents[1]


def test_blur_query_normal_equations():
    n = 64
    op = O.CircularOperator(O.kernel_to_transfer(O.gaussian_kernel(9, 1.5), n))
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, n, n, generator=g, dtype=torch.float64)
    y = torch.randn(2, 3, n, n, generator=g, dtype=torch.float64)
    sigma = torch.tensor([0.3, 4.0], dtype=torch.float64)
    sy = 0.05
    mu, _ = O.linear_pivot(z, y, sigma, op, sy)
    s = (sigma ** -2).view(-1, 1, 1, 1)
    lhs = s * torch.fft.fft2(mu) + op.H2 / sy ** 2 * torch.fft.fft2(mu)
    rhs = s * torch.fft.fft2(z) + op.H.conj() * torch.fft.fft2(y) / sy ** 2
    assert torch.allclose(lhs, rhs, rtol=1e-9, atol=1e-6)


def test_sr_query_stationarity():
    n = 64
    op = O.SeparableOperator.resizer(n, 0.25)
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, 3, n, n, generator=g, dtype=torch.float64)
    y = torch.randn(2, 3, op.m, op.m, generator=g, dtype=torch.float64)
    sigma = torch.tensor([0.5, 3.0], dtype=torch.float64)
    sy = 0.02
    mu = O.sr_pivot(z, y, sigma, op, sy)
    s = (sigma ** -2).view(-1, 1, 1, 1)
    grad = s * (mu - z) + op.R.T @ (op.R @ mu @ op.R.T - y) @ op.R / sy ** 2
    assert grad.abs().max() < 1e-6 * (s.max() * mu.abs().max())


def test_mask_query_closed_form():
    g = torch.Generator().manual_seed(2)
    mask = torch.rand(2, 1, 16, 16, generator=g) > 0.4
    fe = O.MaskFrontend(mask, sigma_y=0.1)
    z = torch.randn(2, 3, 16, 16, generator=g, dtype=torch.float64)
    y = torch.randn(2, 3, 16, 16, generator=g, dtype=torch.float64) * mask
    sigma = torch.tensor([0.2, 2.0], dtype=torch.float64)
    mu = fe.pivot(z, y, sigma)
    s = (sigma ** -2).view(-1, 1, 1, 1)
    m = mask.double()
    assert torch.allclose(mu, (s * z + m * y / 0.01) / (s + m / 0.01))


def test_training_operator_stream_matches_paper_run():
    """First steps of the training operator stream at seed 0, as in the paper's FFHQ training run."""
    expect = [("gauss", 0.069913, dict(std=0.821502)),
              ("motion", 0.039713, dict(kseed=1000001, size=75, intensity=0.745274)),
              ("sr", 0.015146, dict(scale=2)),
              ("motion", 0.08373, dict(kseed=1000003, size=83, intensity=0.254134)),
              ("inpaint_box", 0.082491, {}), ("inpaint_random", 0.02928, {}),
              ("gauss", 0.05771, dict(std=3.37785)), ("gauss", 0.013462, dict(std=2.766151)),
              ("sr", 0.014775, dict(scale=2)), ("inpaint_box", 0.050013, {}), ("sr", 0.014658, dict(scale=2)),
              ("sr", 0.013221, dict(scale=4))]
    sampler = O.OperatorSampler("m2", 0, 64, "cpu", workers=0)
    for step, (fam, sy, extra) in enumerate(expect):
        rec = sampler.get(step).record
        assert rec["family"] == fam and rec["sigma_y"] == sy, (step, rec)
        for k, v in extra.items():
            assert rec[k] == v, (step, k, rec)
    for step, nnz, kmax in ((1, 291, 0.009421), (3, 504, 0.004994)):
        k = sampler.producer.compute(step)["kernel"]
        assert (k > 0).sum() == nnz and round(float(k.max()), 6) == kmax


def test_benchmark_motion_kernels():
    spec = json.loads((ROOT / "configs/benchmark/ffhq.json").read_text())
    motion = [c["cfg"] for c in spec["configs"] if c["family"] == "motion"]
    assert len(motion) == 14
    k = O.load_task(motion[0]).op.kernel
    assert np.isclose(k.sum(), 1.0) and (k > 0).sum() == 436 and round(float(k.max()), 6) == 0.00779


SPECS = ("benchmark", "independent_test", "stress")
STRESS_GROUPS = dict(weak_freq_motion=14, motion_s353=2, random95=1, box192=1, gauss91=3, sr16=2)


def _spec(kind, domain):
    return json.loads((ROOT / "configs" / kind / f"{domain}.json").read_text())


@pytest.mark.parametrize("kind", SPECS)
def test_evaluation_specs_are_consistent(kind):
    from gcpt.geometry import family_of_cfg
    by_domain = {d: _spec(kind, d) for d in ("ffhq", "imagenet")}
    for d, s in by_domain.items():
        im, cs = s["images"], s["configs"]
        assert s["domain"] == d and len(im["ids"]) == len(im["rows"]) == len(set(im["ids"])) == 64
        if d == "imagenet":
            assert len(im["files"]) == 64
        assert len({c["name"] for c in cs}) == len(cs) and all(c["cfg"]["name"] == c["name"] for c in cs)
        for c in cs:
            assert family_of_cfg(c["cfg"]) == c["family"]
        if kind == "stress":
            assert {g: sum(c["group"] == g for c in cs) for g in STRESS_GROUPS} == STRESS_GROUPS and len(cs) == 23
        else:
            assert len(cs) == 70 and all(sum(c["family"] == f for c in cs) == 14 for f in
                                         ("motion", "gauss", "sr", "inpaint_random", "inpaint_box"))
    assert [c["cfg"] for c in by_domain["ffhq"]["configs"]] == [c["cfg"] for c in by_domain["imagenet"]["configs"]]


def test_test_images_are_shared_by_the_stress_tests_and_unseen_in_the_benchmark():
    for d in ("ffhq", "imagenet"):
        t, s, b = _spec("independent_test", d), _spec("stress", d), _spec("benchmark", d)
        assert t["images"] == s["images"] and (t["meas_seed"], t["batch"]) == (s["meas_seed"], s["batch"])
        assert not set(t["images"]["ids"]) & set(b["images"]["ids"])


@pytest.mark.parametrize("kind", ("independent_test", "stress"))
def test_test_operators_load(kind):
    cs = [c["cfg"] for c in _spec(kind, "ffhq")["configs"] if c["cfg"]["kind"] in ("linear", "sr")]
    for cfg in cs:
        if cfg["operator"]["type"] == "motion":
            assert np.isclose(O.load_task(cfg).op.kernel.sum(), 1.0)
        else:
            O.load_task(cfg)
    assert sum(c["operator"]["type"] == "motion" for c in cs) == (14 if kind == "independent_test" else 16)
