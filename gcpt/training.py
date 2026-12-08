"""Training data, EMA and logging helpers shared by gcpt.train_ours and gcpt.train_eps_ft.

Images are read from the uint8 arrays of scripts/prepare_ffhq.py (rows 0 to 59999) and scripts/prepare_imagenet.py.
The tuples of global step k come from generators keyed by (seed, k): CPU stream 0 gives the image rows, x-flips and
timesteps, device stream 1 the diffusion noise and the measurement noise, so resuming needs no stream state.
"""
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .data import split_ids, stream_generator


class ImageRows:
    """Contiguous row range of a uint8 NHWC .npy array; rows are read with parallel os.pread calls (GIL released),
    which keeps up with random access on parallel file systems where single-threaded memory-map reads are slow."""

    ROW_BYTES = 256 * 256 * 3

    def __init__(self, npy_path, rows=None, threads=16):
        self.path = str(npy_path)
        self.arr = np.load(self.path, mmap_mode="r")
        assert self.arr.dtype == np.uint8 and self.arr.shape[1:] == (256, 256, 3), self.arr.shape
        assert self.arr.flags["C_CONTIGUOUS"]
        a, b = rows if rows is not None else (0, self.arr.shape[0])
        assert 0 <= a < b <= self.arr.shape[0]
        self.offset, self.n = a, b - a
        self.data_offset = self.arr.offset                         # byte offset of row 0 (after the .npy header)
        self.threads = threads
        self._fd, self._pool = None, None

    def __len__(self):
        return self.n

    def _row(self, r):
        b = os.pread(self._fd, self.ROW_BYTES, self.data_offset + int(r) * self.ROW_BYTES)
        assert len(b) == self.ROW_BYTES
        return b

    def load(self, idx):
        """uint8 tensor [B, 3, 256, 256] (CPU) for row indices idx (relative to the range), order preserved."""
        idx = np.asarray(idx, dtype=np.int64) + self.offset
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
            self._pool = ThreadPoolExecutor(max_workers=self.threads)
        bufs = list(self._pool.map(self._row, idx))
        out = np.frombuffer(b"".join(bufs), dtype=np.uint8).reshape(len(idx), 256, 256, 3)
        return torch.from_numpy(out.copy()).permute(0, 3, 1, 2).contiguous()


def training_images(source, path):
    """FFHQ: the adaptation rows 0-59999 of the FFHQ-256 array; ImageNet: every row of the training array."""
    if source == "ffhq":
        ids = split_ids("adaptation")
        return ImageRows(path, (int(ids[0]), int(ids[-1]) + 1))
    assert source == "in", source
    return ImageRows(path, None)


def to_float(u8, device):
    return u8.to(device, non_blocking=True).float() / 127.5 - 1.0


@dataclass
class StepIndices:
    rows: torch.Tensor          # [B] int64
    flip: torch.Tensor          # [B] bool
    t: torch.Tensor             # [B] int64 native timesteps


def step_indices(seed, step, n_rows, batch, num_steps=1000):
    g = stream_generator(seed, step, 0, "cpu")
    rows = torch.randint(n_rows, (batch,), generator=g)
    flip = torch.randint(2, (batch,), generator=g).bool()
    t = torch.randint(num_steps, (batch,), generator=g)
    return StepIndices(rows, flip, t)


def step_noise(seed, step, batch, meas_shape, device, image_shape=(3, 256, 256)):
    g = stream_generator(seed, step, 1, device)
    eps = torch.randn((batch, *image_shape), generator=g, device=device)
    eta = torch.randn((batch, *meas_shape), generator=g, device=device)
    return eps, eta


class Prefetcher:
    """Loads the uint8 images of upcoming steps in a background thread (indices are known in advance)."""

    def __init__(self, source, seed, batch, rank_slice, depth=2):
        self.source, self.seed, self.batch, self.sl = source, seed, batch, rank_slice
        self.pool = ThreadPoolExecutor(max_workers=depth)
        self.depth = depth
        self.pending = {}

    def _job(self, step):
        ind = step_indices(self.seed, step, len(self.source), self.batch)
        return ind, self.source.load(ind.rows[self.sl].numpy())

    def get(self, step):
        for s in range(step, step + self.depth + 1):
            if s not in self.pending:
                self.pending[s] = self.pool.submit(self._job, s)
        for s in [s for s in self.pending if s < step]:
            self.pending.pop(s).cancel()
        return self.pending.pop(step).result()


def ema_beta(batch, nimg, halflife_kimg, rampup):
    h = halflife_kimg * 1000
    if rampup is not None:
        h = min(h, nimg * rampup)
    return 0.5 ** (batch / max(h, 1e-8))


class Stats:
    def __init__(self):
        self.d = {}

    def add(self, k, v, n=1):
        s, c = self.d.get(k, (0.0, 0))
        self.d[k] = (s + float(v) * n, c + n)

    def addv(self, k, t):
        if t is not None and t.numel():
            self.add(k, float(t.double().mean()), int(t.numel()))

    def out(self):
        r = {k: s / max(c, 1) for k, (s, c) in self.d.items()}
        self.d = {}
        return r


def gnorm(grads):
    gs = [g for g in grads if g is not None]
    if not gs:
        return 0.0
    return float(torch.sqrt(sum(g.double().pow(2).sum() for g in gs)))


def environment():
    env = dict(python=platform.python_version(), torch=torch.__version__, hip=getattr(torch.version, "hip", None),
               cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        env["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)
