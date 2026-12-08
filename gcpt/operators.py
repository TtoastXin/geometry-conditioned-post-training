"""Measurement operators of the five families, their EPS queries and the training operator stream.

Families: motion and Gaussian deblurring (circular convolution), super-resolution (bicubic Resizer, an exact separable
linear map) and inpainting with random or box masks. y = A x0 + sigma_y eta with eta ~ N(0, I).

EPS query of the diffusion state z_t = x0 + sigma_t eps and y, computed in float64:
    Sigma^-1 = sigma_t^-2 I + A^T A / sigma_y^2,   mu = Sigma (sigma_t^-2 z_t + A^T y / sigma_y^2)
The side input is y (nearest-neighbour upsampled for SR) divided by sqrt(SIGMA_DATA^2 + sigma_y^2).

Training stream (OperatorSampler): one family per optimizer step for the whole batch, sigma_y ~ log-U[0.01, 0.1],
motion size in {31, 33, ..., 91} and intensity ~ U[0.2, 0.8], Gaussian std ~ log-U[0.5, 5], SR scale in {2, 4, 8},
random missing fraction ~ U(0.3, 0.9) and box sides in {32, ..., 160} per image. All draws are keyed by the step, so
resuming needs no sampler state. Motion kernels come from the DPS generator (scripts/fetch_motionblur.py) with a local
numpy RandomState, so a kernel depends only on its size, intensity and seed.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import pi

import numpy as np
import torch
import torch.nn.functional as F

from .data import stream_generator

try:
    from .third_party.motionblur import Kernel, polar2z
    from .third_party.motionblur import eps as _MB_EPS
except ImportError as e:  # the file is not distributed with this repository (no upstream license)
    raise ImportError("gcpt/third_party/motionblur.py is missing: run `python scripts/fetch_motionblur.py` "
                      "(see README, Installation)") from e

SIGMA_DATA = 0.5
TRAIN_MOTION_STRIDE = 1_000_000          # steps per training seed; seeds of training seed s: [1e6 (1+s), 1e6 (2+s))
MAX_TRAIN_SEED = 100
STREAM_OP_CPU, STREAM_OP_DEV = 3, 4      # stream ids of gcpt.data.stream_generator (0-2 are the training tuple)
STREAM_M2_MOTION = 5
FAMILIES_M2 = ("motion", "gauss", "sr", "inpaint_random", "inpaint_box")
M2 = dict(sigma_y=(0.01, 0.1), motion_size=(31, 91), motion_intensity=(0.2, 0.8), gauss_std=(0.5, 5.0),
          sr_scales=(2, 4, 8), random_miss=(0.3, 0.9), box_side=(32, 160))
SIGMA_Y = 0.05


# ----------------------------------------------------------------------------------------------
# kernels and circular convolution
def gaussian_kernel(size, std):
    c = size // 2
    ax = np.arange(size, dtype=np.float64) - c
    k = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2.0 * std ** 2))
    return k / k.sum()


class _LocalKernel(Kernel):
    """motionblur.Kernel with every numpy.random call taken from self.rng (same call order as the original)."""

    def __init__(self, size, intensity, rng):
        super().__init__(size=size, intensity=intensity)
        self.rng = rng

    def _createPath(self):
        r = self.rng
        self.MAX_PATH_LEN = 0.75 * self.DIAGONAL * (r.uniform() + r.uniform(0, self.INTENSITY ** 2))
        steps = []
        while sum(steps) < self.MAX_PATH_LEN:
            step = r.beta(1, 30) * (1 - self.INTENSITY + _MB_EPS) * self.DIAGONAL
            if step < self.MAX_PATH_LEN:
                steps.append(step)
        self.NUM_STEPS = len(steps)
        self.STEPS = np.asarray(steps)
        self.MAX_ANGLE = r.uniform(0, self.INTENSITY * pi)
        self.JITTER = r.beta(2, 20)
        angles = [r.uniform(low=-self.MAX_ANGLE, high=self.MAX_ANGLE)]
        while len(angles) < self.NUM_STEPS:
            angle = r.triangular(0, self.INTENSITY * self.MAX_ANGLE, self.MAX_ANGLE + _MB_EPS)
            if r.uniform() < self.JITTER:
                angle *= - np.sign(angles[-1])
            else:
                angle *= np.sign(angles[-1])
            angles.append(angle)
        self.ANGLES = np.asarray(angles)
        self.path_complex = np.cumsum(polar2z(self.STEPS, self.ANGLES))
        self.com_complex = sum(self.path_complex) / self.NUM_STEPS
        center_of_kernel = (self.x + 1j * self.y) / 2
        self.path_complex -= self.com_complex
        self.path_complex *= np.exp(1j * r.uniform(0, pi))
        self.path_complex += center_of_kernel
        self.path = [(i.real, i.imag) for i in self.path_complex]


def motion_kernel_local(size, intensity, seed):
    """DPS motion kernel of numpy seed `seed`, float64, sum 1 (no global RNG state)."""
    k = _LocalKernel((int(size), int(size)), float(intensity), np.random.RandomState(int(seed))).kernelMatrix
    k = k.astype(np.float64)
    return k / k.sum()


def transform_kernel(k, name="id"):
    """Dihedral transform of a square kernel about its centre pixel."""
    f = {"id": lambda a: a, "rot90": lambda a: np.rot90(a, 1), "rot180": lambda a: np.rot90(a, 2),
         "rot270": lambda a: np.rot90(a, 3), "transpose": lambda a: a.T, "antitranspose": lambda a: np.rot90(a, 2).T,
         "flipud": lambda a: a[::-1], "fliplr": lambda a: a[:, ::-1]}[name]
    return np.ascontiguousarray(f(np.asarray(k, dtype=np.float64)))


def kernel_to_transfer(kernel, image_size):
    """DFT of the kernel embedded with its centre at the origin (circular convolution)."""
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    assert kh % 2 == 1 and kw % 2 == 1 and kh <= image_size and kw <= image_size
    pad = np.zeros((image_size, image_size), dtype=np.float64)
    pad[:kh, :kw] = k
    pad = np.roll(pad, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


class CircularOperator:
    """A x = ifft2(H * fft2(x)) with transfer function H (complex128, shape [H, W]); H is the DFT of the kernel embedded
    in an image-sized array with its centre at pixel (0, 0). Kernels are real, so A maps real images to real images."""

    def __init__(self, transfer, name="op"):
        self.name = name
        self.H = torch.as_tensor(transfer, dtype=torch.complex128)
        self.H2 = (self.H.abs() ** 2).real

    @classmethod
    def from_kernel(cls, kernel, image_size, name="blur"):
        op = cls(kernel_to_transfer(kernel, image_size), name=name)
        op.kernel = np.asarray(kernel, dtype=np.float64)
        return op

    def to(self, device):
        self.H = self.H.to(device)
        self.H2 = self.H2.to(device)
        return self

    def _apply(self, x, mult):
        dtype = x.dtype
        xf = torch.fft.fft2(x.double())
        return torch.fft.ifft2(xf * mult).real.to(dtype)

    def forward(self, x):
        return self._apply(x, self.H)


def _s(sigma_t):
    return (sigma_t.double() ** -2).view(-1, 1, 1, 1)


def linear_pivot(z, y, sigma_t, op, sigma_y):
    """EPS query of a circular operator with Sigma_y = sigma_y^2 I (Fourier domain):
    Sigma(w) = (s + |H(w)|^2 / sigma_y^2)^-1, mu(w) = (s z(w) + conj(H(w)) y(w) / sigma_y^2) Sigma(w), s = sigma_t^-2.
    Returns (mu, Sigma) with Sigma the Fourier-diagonal covariance."""
    py = 1.0 / sigma_y ** 2
    s = _s(sigma_t)
    prec = s + op.H2 * py
    zf = torch.fft.fft2(z.double())
    num = s * zf + op.H.conj() * torch.fft.fft2(y.double()) * py
    mu = torch.fft.ifft2(num / prec).real
    return mu.to(z.dtype), 1.0 / prec


@dataclass
class LinearTask:
    name: str
    op: CircularOperator
    sigma_y: float
    meta: dict = field(default_factory=dict)
    kind: str = "linear"

    def to(self, device):
        self.op.to(device)
        return self

    def simulate(self, x0, eta):
        return self.op.forward(x0) + self.sigma_y * eta


# ----------------------------------------------------------------------------------------------
# super-resolution: the DPS / DAPS bicubic Resizer as an exact separable operator
#
# The Resizer resizes each spatial axis with a fixed 1D linear map R (out x in): antialiased cubic kernel (stretched by
# 1/scale), weights normalised to sum 1, reflect boundary handling. resizer_matrix rebuilds R from the same formula and
# rounds the weights to float32 exactly as the Resizer stores them, so A x = R X R^T (per channel) is the same operator.
# EPS query for A = R (x) R with the thin SVD R = U S V^T (V: n x m): on the row space of A (basis V (x) V) the
# precision is s + kappa_ij with kappa_ij = S_i^2 S_j^2 / sigma_y^2, on the null space it is s. With the coefficient
# map P(X) = V^T X V and its adjoint Q(C) = V C V^T:
#     mu = z + Q((S_i S_j (U^T Y U)_ij / sigma_y^2 - kappa_ij P(z)_ij) / (s + kappa_ij))
def _cubic(x):
    absx = np.abs(x)
    absx2 = absx ** 2
    absx3 = absx ** 3
    return ((1.5 * absx3 - 2.5 * absx2 + 1) * (absx <= 1) +
            (-0.5 * absx3 + 2.5 * absx2 - 4 * absx + 2) * ((1 < absx) & (absx <= 2)))


def resizer_matrix(in_length, scale, antialiasing=True):
    """Dense 1D Resizer matrix R (out_length x in_length), float64 holding the Resizer's float32 weights.

    Same steps as Resizer.contributions (cubic kernel, width 4): output-centre matching, field of view of
    ceil(width) + 2 taps, weight normalisation, mirror indexing; repeated mirrored indices accumulate."""
    out_length = int(np.uint(np.ceil(in_length * scale)))
    kernel_width = 4.0
    aa = bool(antialiasing) and scale < 1
    fixed_kernel = (lambda arg: scale * _cubic(scale * arg)) if aa else _cubic
    if aa:
        kernel_width *= 1.0 / scale
    out_coordinates = np.arange(1, out_length + 1)
    shifted_out_coordinates = out_coordinates - (out_length - in_length * scale) / 2
    match_coordinates = shifted_out_coordinates / scale + 0.5 * (1 - 1 / scale)
    left_boundary = np.floor(match_coordinates - kernel_width / 2)
    expanded_kernel_width = np.ceil(kernel_width) + 2
    fov = np.squeeze(np.int16(np.expand_dims(left_boundary, axis=1) + np.arange(expanded_kernel_width) - 1))
    w = fixed_kernel(1.0 * np.expand_dims(match_coordinates, axis=1) - fov - 1)
    sw = np.sum(w, axis=1)
    sw[sw == 0] = 1.0
    w = 1.0 * w / np.expand_dims(sw, axis=1)
    mirror = np.uint(np.concatenate((np.arange(in_length), np.arange(in_length - 1, -1, step=-1))))
    fov = mirror[np.mod(fov, mirror.shape[0])].astype(np.int64)
    w = w.astype(np.float32).astype(np.float64)          # the Resizer keeps float32 weights
    R = np.zeros((out_length, in_length), dtype=np.float64)
    rows = np.repeat(np.arange(out_length)[:, None], fov.shape[1], axis=1)
    np.add.at(R, (rows, fov), w)
    return R


class SeparableOperator:
    """A X = R X R^T on every channel of [B, C, n, n] images; thin SVD cached for the exact query."""

    def __init__(self, R, name="resizer"):
        self.name = name
        self.R = torch.as_tensor(R, dtype=torch.float64)
        U, S, Vh = torch.linalg.svd(self.R, full_matrices=False)
        self.U, self.S, self.V = U, S, Vh.T.contiguous()
        self.n = self.R.shape[1]
        self.m = self.R.shape[0]

    @classmethod
    def resizer(cls, image_size, scale, antialiasing=True):
        return cls(resizer_matrix(image_size, scale, antialiasing), name=f"resizer_x{round(1 / scale)}")

    def to(self, device):
        for k in ("R", "U", "S", "V"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def meas_shape(self, x_shape):
        return (*x_shape[:-2], self.m, self.m)

    def forward(self, x):
        return (self.R @ x.double() @ self.R.T).to(x.dtype)

    def coef(self, x):
        """P(x) = V^T X V (row-space coefficients, [B, C, m, m])."""
        return self.V.T @ x.double() @ self.V

    def from_coef(self, c):
        return self.V @ c @ self.V.T

    def kappa(self, sigma_y):
        s2 = self.S ** 2
        return (s2[:, None] * s2[None, :] / sigma_y ** 2).view(1, 1, self.m, self.m)


def sr_pivot(z, y, sigma_t, op, sigma_y):
    """Exact mu for A = R (x) R, Sigma_y = sigma_y^2 I."""
    s = _s(sigma_t)
    kap = op.kappa(sigma_y)
    uyu = op.U.T @ y.double() @ op.U
    num = (op.S[:, None] * op.S[None, :]) * uyu / sigma_y ** 2 - kap * op.coef(z)
    return (z.double() + op.from_coef(num / (s + kap))).to(z.dtype)


@dataclass
class SRTask:
    name: str
    op: SeparableOperator
    sigma_y: float
    meta: dict = field(default_factory=dict)
    kind: str = "sr"

    def to(self, device):
        self.op.to(device)
        return self

    def meas_shape(self, x_shape):
        return self.op.meas_shape(x_shape)

    def simulate(self, x0, eta):
        """eta has the measurement shape [B, C, m, m]."""
        return self.op.forward(x0) + self.sigma_y * eta

    def pivot(self, z, y, sigma):
        return sr_pivot(z, y, sigma, self.op, self.sigma_y)


def load_sr_task(cfg, image_size=256):
    o = cfg["operator"]
    assert o["type"] == "resizer" and o.get("kernel", "cubic") == "cubic"
    op = SeparableOperator.resizer(image_size, float(o["scale"]), bool(o.get("antialiasing", True)))
    return SRTask(cfg["name"], op, float(cfg["sigma_y"]), meta=cfg)


def load_linear_task(cfg, image_size=256):
    """Circular blur task from a config dict: operator type gaussian {size, std} or motion {size, intensity, seed,
    optional transform}."""
    o = cfg["operator"]
    if o["type"] == "gaussian":
        op = CircularOperator.from_kernel(gaussian_kernel(o["size"], o["std"]), image_size, "gaussian")
    elif o["type"] == "motion":
        k = transform_kernel(motion_kernel_local(o["size"], o["intensity"], o["seed"]), o.get("transform", "id"))
        op = CircularOperator.from_kernel(k, image_size, o.get("label", "motion"))
    else:
        raise ValueError(o["type"])
    sy = float(cfg["sigma_y"])
    return LinearTask(cfg["name"], op, sy, meta=cfg)


def load_task(cfg, image_size=None):
    """Blur (kind linear) or super-resolution (kind sr) task from a config dict."""
    image_size = image_size or int(cfg.get("image_size", 256))
    if cfg["kind"] == "sr":
        return load_sr_task(cfg, image_size)
    return load_linear_task(cfg, image_size)


# ----------------------------------------------------------------------------------------------
# frontends: simulation, EPS query and side input of one operator (or of per-image masks)
class Frontend:
    """Circular blur (task kind 'linear') or Resizer SR (task kind 'sr') with the row-slicing interface of the
    per-image mask frontend."""

    def __init__(self, task):
        assert task.kind in ("linear", "sr"), task.kind
        assert not math.isinf(task.sigma_y), "tasks have a measurement"
        self.task = task
        self.kind = task.kind
        self.sigma_y = float(task.sigma_y)
        self.y_scale = 1.0 / math.sqrt(SIGMA_DATA ** 2 + self.sigma_y ** 2)

    def to(self, device):
        self.task.to(device)
        return self

    def meas_shape(self, x_shape):
        return self.task.meas_shape(x_shape) if self.kind == "sr" else tuple(x_shape)

    def simulate(self, x0, eta):
        return self.task.simulate(x0, eta)

    def pivot(self, z, y, sigma):
        """Exact EPS query mu(z, y, sigma) (float64 arithmetic, output dtype of z)."""
        if self.kind == "linear":
            mu, _ = linear_pivot(z, y, sigma, self.task.op, self.sigma_y)
            return mu
        return self.task.pivot(z, y, sigma)

    def y_lift(self, y, image_size=256):
        if self.kind == "linear":
            return y
        f = image_size // y.shape[-1]
        assert f * y.shape[-1] == image_size
        return F.interpolate(y, scale_factor=f, mode="nearest")

    def side(self, y):
        return self.y_lift(y) * self.y_scale

    def inputs(self, z, y, sigma):
        """(EPS query, side input) at canonical state z, measurement y and noise level sigma [B]."""
        side = self.side(y)
        return self.pivot(z, y, sigma), side

    def rows(self, sl):
        return self


def blur_frontend(H, sigma_y=SIGMA_Y, name="blur"):
    return Frontend(LinearTask(name, CircularOperator(H, name=name), float(sigma_y)))


class MaskFrontend:
    """Noisy inpainting with per-image observed masks [B or 1, 1, H, W] (bool, 1 = observed), exact diagonal query:
    y_lift = M (x0 + sigma_y eta) (missing pixels 0), Sigma^-1 = sigma^-2 I + sigma_y^-2 M,
    mu = Sigma (sigma^-2 z + sigma_y^-2 M y_lift)."""

    kind = "mask"

    def __init__(self, mask, sigma_y=SIGMA_Y, name="mask"):
        assert mask.dim() == 4 and mask.shape[1] == 1
        self.mask = mask.bool()
        self.sigma_y = float(sigma_y)
        self.y_scale = 1.0 / math.sqrt(SIGMA_DATA ** 2 + self.sigma_y ** 2)
        self.name = name

    def to(self, device):
        self.mask = self.mask.to(device)
        return self

    def rows(self, sl):
        return self if self.mask.shape[0] == 1 else MaskFrontend(self.mask[sl], self.sigma_y, self.name)

    def meas_shape(self, x_shape):
        return tuple(x_shape)

    def simulate(self, x0, eta):
        m = self.mask.to(x0.dtype)
        return m * (x0 + self.sigma_y * eta)

    def precision(self, sigma):
        """Pixel-diagonal Sigma^-1 = sigma^-2 + sigma_y^-2 M, float64 [B, 1, H, W]."""
        return (sigma.double() ** -2).view(-1, 1, 1, 1) + self.mask.double() / self.sigma_y ** 2

    def pivot(self, z, y, sigma):
        s = (sigma.double() ** -2).view(-1, 1, 1, 1)
        num = s * z.double() + self.mask.double() * y.double() / self.sigma_y ** 2
        return (num / self.precision(sigma)).to(z.dtype)

    def y_lift(self, y, image_size=256):
        return y

    def side(self, y):
        return self.y_lift(y) * self.y_scale

    def inputs(self, z, y, sigma):
        """(EPS query, side input) at canonical state z, measurement y and noise level sigma [B]."""
        side = self.side(y)
        return self.pivot(z, y, sigma), side


def random_masks(g_cpu, g_dev, n, size, device, lo, hi):
    """(observed bool [n,1,size,size], missing fractions [n]) with exactly round(rho size^2) missing pixels per image:
    rho ~ U(lo, hi) per image (CPU generator), the missing pixels are the smallest entries of a float64 uniform field
    drawn on the device, stable ordering."""
    rho = lo + (hi - lo) * torch.rand(n, generator=g_cpu, dtype=torch.float64)
    n_miss = torch.round(rho * size * size).long()
    u = torch.rand((n, size * size), generator=g_dev, device=device, dtype=torch.float64)
    rank = torch.empty_like(u, dtype=torch.long)
    order = torch.argsort(u, dim=1, stable=True)
    rank.scatter_(1, order, torch.arange(size * size, device=device).expand(n, -1))
    obs = rank >= n_miss.to(device).view(-1, 1)
    return obs.view(n, 1, size, size), n_miss.double() / (size * size)


def box_masks(g_cpu, n, size, device, lo, hi):
    """(observed bool [n,1,size,size], boxes [n,4] = top, left, height, width) with one missing rectangle per image:
    height and width ~ U{lo..hi} independently, top-left uniform such that the box lies inside the image."""
    h = torch.randint(lo, hi + 1, (n,), generator=g_cpu)
    w = torch.randint(lo, hi + 1, (n,), generator=g_cpu)
    top = (torch.rand(n, generator=g_cpu, dtype=torch.float64) * (size - h + 1)).floor().long()
    left = (torch.rand(n, generator=g_cpu, dtype=torch.float64) * (size - w + 1)).floor().long()
    ar = torch.arange(size, device=device)
    rin = (ar.view(1, -1) >= top.to(device).view(-1, 1)) & (ar.view(1, -1) < (top + h).to(device).view(-1, 1))
    cin = (ar.view(1, -1) >= left.to(device).view(-1, 1)) & (ar.view(1, -1) < (left + w).to(device).view(-1, 1))
    miss = rin[:, :, None] & cin[:, None, :]
    return (~miss).view(n, 1, size, size), torch.stack([top, left, h, w], dim=1)


# ----------------------------------------------------------------------------------------------
# training operator stream
def train_motion_seed(seed, step):
    assert 0 <= int(seed) < MAX_TRAIN_SEED and 0 <= int(step) < TRAIN_MOTION_STRIDE, (seed, step)
    return TRAIN_MOTION_STRIDE * (1 + int(seed)) + int(step)


def m2_motion_params(seed, step):
    """(size, intensity) of the motion kernel of a step (CPU stream 5)."""
    g = stream_generator(seed, step, STREAM_M2_MOTION, "cpu")
    lo, hi = M2["motion_size"]
    size = lo + 2 * int(torch.randint((hi - lo) // 2 + 1, (1,), generator=g))
    a, b = M2["motion_intensity"]
    return size, float(a + (b - a) * torch.rand(1, generator=g, dtype=torch.float64))


class MotionKernelProducer:
    """Motion kernels + transfer functions of upcoming steps, computed ahead by `workers` threads (pure functions of the
    step, so the result does not depend on scheduling); workers = 0 computes synchronously."""

    def __init__(self, seed, image_size=256, depth=4, workers=1):
        self.seed_of_step = lambda k: train_motion_seed(seed, k)
        self.image_size = image_size
        self.depth, self.workers = depth, workers
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
        self.pending = {}
        self.seed = int(seed)

    def compute(self, step):
        size, intensity = m2_motion_params(self.seed, step)
        s = train_motion_seed(self.seed, step)
        k = motion_kernel_local(size, intensity, s)
        return dict(step=int(step), seed=s, size=size, intensity=intensity, kernel=k,
                    H=kernel_to_transfer(k, self.image_size))

    def get(self, step):
        if self.pool is None:
            return self.compute(step)
        for s in range(step, step + self.depth + 1):
            if s not in self.pending:
                self.pending[s] = self.pool.submit(self.compute, s)
        for s in [s for s in self.pending if s < step]:
            self.pending.pop(s).cancel()
        return self.pending.pop(step).result()


@dataclass
class StepOp:
    family: str
    fe: object                              # frontend of the whole global batch (.rows(slice) for a subset of rows)
    record: dict = field(default_factory=dict)


class OperatorSampler:
    """Training operator of every global optimizer step (see the module docstring); `get(step)` -> StepOp on
    `device`. The spec string 'm2' is the only stream and is kept in the recorded description."""

    def __init__(self, spec, seed, batch, device, image_size=256, depth=4, workers=1):
        assert spec == "m2", spec
        self.spec, self.seed, self.batch, self.device, self.size = spec, int(seed), int(batch), device, image_size
        self.mode = "m2"
        self.families = FAMILIES_M2
        self.producer = MotionKernelProducer(self.seed, image_size=image_size, depth=depth, workers=workers)
        self.sr_ops = {sc: SeparableOperator.resizer(image_size, 1.0 / sc).to(device) for sc in M2["sr_scales"]}

    def describe(self):
        d = dict(spec=self.spec, mode=self.mode, seed=self.seed, batch=self.batch, granularity="per optimizer step",
                 motion=dict(seed_rule="1e6 (1 + seed) + step", params="stream 5: size, intensity"), sigma_y=SIGMA_Y)
        d.update(families=list(FAMILIES_M2), family_rule="uniform per step, whole global batch", m2=M2)
        return d

    def _m2(self, step):
        g = stream_generator(self.seed, step, STREAM_OP_CPU, "cpu")
        fam = FAMILIES_M2[int(torch.randint(len(FAMILIES_M2), (1,), generator=g))]
        lo, hi = M2["sigma_y"]
        sy = float(math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * float(torch.rand(1, generator=g,
                                                                                            dtype=torch.float64))))
        rec = dict(sigma_y=round(sy, 6))
        if fam == "motion":
            k = self.producer.get(step)
            fe = blur_frontend(k["H"], sigma_y=sy, name=f"motion_{k['seed']}").to(self.device)
            rec.update(kseed=k["seed"], size=k["size"], intensity=round(k["intensity"], 6))
        elif fam == "gauss":
            a, b = M2["gauss_std"]
            std = float(math.exp(math.log(a) + (math.log(b) - math.log(a)) * float(torch.rand(1, generator=g,
                                                                                               dtype=torch.float64))))
            fe = blur_frontend(kernel_to_transfer(gaussian_kernel(61, std), self.size), sigma_y=sy,
                               name="gauss").to(self.device)
            rec.update(std=round(std, 6))
        elif fam == "sr":
            sc = M2["sr_scales"][int(torch.randint(len(M2["sr_scales"]), (1,), generator=g))]
            fe = Frontend(SRTask(f"sr_x{sc}", self.sr_ops[sc], sy))
            rec.update(scale=sc)
        elif fam == "inpaint_random":
            gd = stream_generator(self.seed, step, STREAM_OP_DEV, self.device)
            obs, miss = random_masks(g, gd, self.batch, self.size, self.device, *M2["random_miss"])
            fe = MaskFrontend(obs, sigma_y=sy, name=fam)
            rec.update(miss_mean=float(miss.mean()), miss_min=float(miss.min()), miss_max=float(miss.max()))
        else:
            obs, boxes = box_masks(g, self.batch, self.size, self.device, *M2["box_side"])
            fe = MaskFrontend(obs, sigma_y=sy, name=fam)
            rec.update(box_h_mean=float(boxes[:, 2].double().mean()), box_w_mean=float(boxes[:, 3].double().mean()),
                       miss_mean=float((~obs).double().mean()))
        return StepOp(fam, fe, rec)

    def get(self, step):
        rec = dict(step=int(step))
        op = self._m2(step)
        rec["family"] = op.family
        rec.update(op.record)
        op.record = rec
        return op
