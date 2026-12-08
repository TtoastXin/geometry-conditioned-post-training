"""Command-line entries, measurement manifests and summaries."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FAMS = ("motion", "gauss", "sr", "inpaint_random", "inpaint_box")


@pytest.mark.parametrize("script", ["evaluate.py", "build_benchmark.py", "summarize.py", "export_checkpoint.py",
                                    "prepare_ffhq.py", "prepare_imagenet.py", "fetch_motionblur.py"])
def test_help(script):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("method", ["ours", "eps_ft"])
def test_train_help(method):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--method", method, "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("script", ["evaluate.py", "build_benchmark.py"])
def test_unknown_configurations_are_refused(tmp_path, script):
    spec = dict(domain="ffhq", meas_seed=1, batch=2, images=dict(ids=[1], rows=[1]),
                configs=[dict(name="a", family="gauss", cfg=dict(name="a"))])
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    args = ["--spec", str(tmp_path / "spec.json"), "--images", str(tmp_path / "none.npy"), "--out", str(tmp_path / "o"),
            "--configs", "a", "b"]
    if script == "evaluate.py":
        args += ["--checkpoint", str(tmp_path / "none.pt"), "--manifests", str(tmp_path)]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], capture_output=True, text=True)
    assert r.returncode != 0 and "['b']" in r.stderr


def test_manifest_noise_follows_the_spec_batch(tmp_path):
    from gcpt.benchmark import BenchmarkImages, build_manifest
    from gcpt.data import stream_generator
    from gcpt.operators import load_task
    np.save(tmp_path / "x.npy", (np.random.default_rng(0).random((5, 256, 256, 3)) * 255).astype(np.uint8))
    ds = BenchmarkImages(tmp_path / "x.npy", list(range(5)), list(range(5)))
    cfg = dict(name="g", kind="linear", sigma_y=0.05, operator=dict(type="gaussian", size=9, std=1.0))
    m2 = build_manifest(cfg, ds, 7, device="cpu", batch=2)
    m3 = build_manifest(cfg, ds, 7, device="cpu", batch=3)
    assert m2["batch"] == 2 and m3["batch"] == 3 and not torch.equal(m2["y"], m3["y"])
    x0 = ds.get(np.arange(2, 4))                                  # second batch of 2: noise stream starts at image 2
    eta = torch.randn(x0.shape, generator=stream_generator(7, 2, 0, "cpu"))
    assert torch.equal(m2["y"][2:4], load_task(cfg).simulate(x0, eta).float())


def _summarize(tmp_path, spec, psnr, seeds=(9201,)):
    """Write evaluate.py outputs with per-image PSNR psnr(config, seed, image) and run summarize.py."""
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    for c in spec["configs"]:
        for s in seeds:
            v = psnr(c["name"], s, None)
            if v is None:
                continue
            per = [dict(image_id=i, psnr=psnr(c["name"], s, i), ssim=0.5, lpips=0.2, finite=1.0)
                   for i in spec["images"]["ids"]]
            (runs / f"{c['name']}_nfe005_seed{s}.json").write_text(json.dumps(dict(per_image=per[::-1])))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"), "--runs", str(runs), "--spec",
                        str(tmp_path / "spec.json"), "--nfe", "5", "--seeds", *map(str, seeds), "--out",
                        str(tmp_path / "s.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads((tmp_path / "s.json").read_text())["rows"][0], r.stdout


def test_summarize_averages_seeds_configurations_and_families(tmp_path):
    spec = dict(domain="ffhq", images=dict(ids=[1, 2]),
                configs=[dict(name=f"{f}_{k}", family=f) for f in FAMS for k in range(2)])
    level = {f: 10.0 * (j + 1) for j, f in enumerate(FAMS)}

    def psnr(name, seed, i):
        f, k = name.rsplit("_", 1)
        return level[f] + int(k) + (0 if i is None else i) + (seed - 9201)
    row, out = _summarize(tmp_path, spec, psnr, seeds=(9201, 9202))
    assert row["complete"] and not row["missing"]
    for f in FAMS:                                                # mean over 2 configs, 2 images, 2 seeds
        assert row["family"][f]["psnr"] == pytest.approx(level[f] + 0.5 + 1.5 + 0.5)
    assert row["macro"]["psnr"] == pytest.approx(np.mean([level[f] for f in FAMS]) + 2.5)
    assert row["per_seed_macro"]["9202"]["psnr"] - row["per_seed_macro"]["9201"]["psnr"] == pytest.approx(1.0)
    assert "macro PSNR" in out


def test_summarize_reports_missing_outputs(tmp_path):
    spec = dict(domain="ffhq", images=dict(ids=[1, 2]), configs=[dict(name=f, family=f) for f in FAMS])
    row, out = _summarize(tmp_path, spec, lambda name, seed, i: None if name == "sr" else 30.0)
    assert not row["complete"] and row["missing"] == ["sr_nfe005_seed9201.json"] and "family" not in row
    assert "missing" in out


def test_summarize_reports_stress_groups(tmp_path):
    groups = dict(g_a=dict(a1=30.0, a2=20.0), g_b=dict(b1=10.0))
    spec = dict(domain="ffhq", images=dict(ids=[1, 2]),
                configs=[dict(name=c, family="motion", group=g) for g, cs in groups.items() for c in cs])
    value = {c: v for cs in groups.values() for c, v in cs.items()}
    row, _ = _summarize(tmp_path, spec, lambda name, seed, i: value[name] + (i or 0))
    assert row["complete"] and "macro" not in row and list(row["group"]) == ["g_a", "g_b"]
    assert row["group"]["g_a"]["psnr"] == 26.5 and row["group"]["g_b"]["psnr"] == 11.5
