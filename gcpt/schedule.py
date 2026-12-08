"""Native VP-DDPM schedule of the pretrained checkpoint and canonical-coordinate maps.

Native state:     x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps
Canonical state:  z_t = x_t / sqrt(abar_t) = x_0 + sigma_t eps,  sigma_t = sqrt((1 - abar_t) / abar_t)
Hence abar = 1 / (1 + sigma^2) exactly, and the native input scale is 1 / sqrt(1 + sigma^2).
"""
import numpy as np
import torch


class VPSchedule:
    def __init__(self, num_steps=1000, beta_start=1e-4, beta_end=0.02):
        # guided-diffusion "linear" schedule: scale = 1000 / T.
        scale = 1000.0 / num_steps
        self.num_steps = num_steps
        self.betas = np.linspace(scale * beta_start, scale * beta_end, num_steps, dtype=np.float64)
        self.alphas_cumprod = np.cumprod(1.0 - self.betas)
        self.sigmas = np.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod)
        self._log_sigmas = np.log(self.sigmas)

    @property
    def sigma_min(self):
        return float(self.sigmas[0])

    @property
    def sigma_max(self):
        return float(self.sigmas[-1])

    def sigma_of_t(self, t):
        """Canonical sigma for integer native timesteps (tensor or array)."""
        if isinstance(t, torch.Tensor):
            table = torch.as_tensor(self.sigmas, device=t.device)
            return table[t.long()]
        return self.sigmas[np.asarray(t, dtype=np.int64)]

    def t_of_sigma(self, sigma):
        """Continuous native timestep for a canonical sigma.

        Piecewise-linear interpolation of t in log(sigma) over the discrete grid; exact on
        grid points. Clamped to [0, T-1] outside the grid range.
        """
        is_tensor = isinstance(sigma, torch.Tensor)
        s = sigma.detach().double().cpu().numpy() if is_tensor else np.asarray(sigma, dtype=np.float64)
        t = np.interp(np.log(s), self._log_sigmas, np.arange(self.num_steps, dtype=np.float64))
        if is_tensor:
            return torch.as_tensor(t, device=sigma.device)
        return t

    @staticmethod
    def native_scale(sigma):
        """sqrt(abar) = 1 / sqrt(1 + sigma^2)."""
        return 1.0 / torch.sqrt(1.0 + sigma.double() ** 2)
