"""Evaluation sets: the images of a specification and the measurement manifests built from them.

A manifest holds one measurement y per image for one operator configuration. The noise is drawn on the GPU in batches
of `batch` images, eta = randn from gcpt.data.stream_generator(meas_seed, batch_start, 0), and y = A x0 + sigma_y eta.
Masks are drawn first, from streams 3 (CPU) and 4 (GPU) of stream_generator(mask_seed, 0, .). meas_seed and batch are
fields of the specification (configs/benchmark/, configs/independent_test/, configs/stress/).
"""
import json
from pathlib import Path

import numpy as np
import torch

from .data import stream_generator
from .operators import MaskFrontend, box_masks, load_task, random_masks

BATCH = 25                                    # common benchmark
MEAS_SEED = {"ffhq": 4201, "imagenet": 4202}  # common benchmark


class BenchmarkImages:
    """Rows of a uint8 [N, 256, 256, 3] image array, returned as float NCHW batches in [-1, 1]. `ids` are the image
    numbers written into manifests and outputs (FFHQ image numbers, ILSVRC2012 validation numbers)."""

    def __init__(self, npy_path, rows, ids, device="cpu"):
        arr = np.load(npy_path, mmap_mode="r")
        self.ids = np.asarray(ids)
        self.images = torch.from_numpy(np.ascontiguousarray(arr[np.asarray(rows)])).permute(0, 3, 1, 2)
        self.device = device

    def __len__(self):
        return len(self.ids)

    def get(self, idx):
        x = self.images[torch.as_tensor(idx, dtype=torch.long)].to(self.device, non_blocking=True)
        return x.float() / 127.5 - 1.0


def domain_images(spec, array, device="cpu"):
    """Images of the 'images' entry of a specification."""
    return BenchmarkImages(array, spec["rows"], spec["ids"], device=device)


@torch.no_grad()
def build_linear(cfg, ds, seed, device="cuda", batch=BATCH):
    """Manifest of a blur or super-resolution configuration."""
    task = load_task(cfg).to(device)
    ys = []
    for i in range(0, len(ds), batch):
        x0 = ds.get(np.arange(i, min(len(ds), i + batch)))
        shape = task.meas_shape(x0.shape) if hasattr(task, "meas_shape") else x0.shape
        g = stream_generator(seed, i, 0, device)
        ys.append(task.simulate(x0, torch.randn(shape, generator=g, device=device)).float().cpu())
    return dict(task=cfg, image_ids=[int(v) for v in ds.ids], y=torch.cat(ys), meas_seed=seed, batch=batch)


@torch.no_grad()
def build_mask(cfg, ds, seed, device="cuda", batch=BATCH):
    """Manifest of a random or box inpainting configuration (one mask per image)."""
    n = len(ds)
    g, gd = stream_generator(cfg["mask_seed"], 0, 3, "cpu"), stream_generator(cfg["mask_seed"], 0, 4, device)
    if cfg["family"] == "inpaint_random":
        obs, stat = random_masks(g, gd, n, 256, device, *cfg["missing_frac"])
    else:
        obs, stat = box_masks(g, n, 256, device, *cfg["side"])
    fe = MaskFrontend(obs, float(cfg["sigma_y"]))
    ys = []
    for i in range(0, n, batch):
        idx = np.arange(i, min(n, i + batch))
        x0 = ds.get(idx)
        eta = torch.randn(x0.shape, generator=stream_generator(seed, i, 0, device), device=device)
        ys.append(fe.rows(slice(i, i + len(idx))).simulate(x0, eta).float().cpu())
    return dict(task=cfg, image_ids=[int(v) for v in ds.ids], y=torch.cat(ys), mask=obs.cpu(), mask_stats=stat.cpu(),
                meas_seed=seed, batch=batch)


def build_manifest(cfg, ds, seed, device="cuda", batch=BATCH):
    if cfg["kind"] == "noisy_mask_iid":
        return build_mask(cfg, ds, seed, device, batch)
    return build_linear(cfg, ds, seed, device, batch)


def load_spec(path):
    """configs/{benchmark,independent_test,stress}/<domain>.json: domain, meas_seed, batch, images {ids, rows} and
    configs [{name, family, cfg, group (stress tests only)}]."""
    return json.loads(Path(path).read_text())
