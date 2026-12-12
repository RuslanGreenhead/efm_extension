"""The two v3.1 toy targets and Gaussian source."""
import math
import numpy as np
import torch
from .utils import randn


class ToyData:
    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 50000)
        raw = np.stack([t * np.cos(t), t * np.sin(t)], axis=1)
        self.center = torch.tensor(raw.mean(0), device=self.device, dtype=torch.float32)
        self.scale = float(np.sqrt(((raw - raw.mean(0)) ** 2).mean() + 0.2 ** 2))
        angle = torch.arange(8, device=self.device) * (2 * math.pi / 8)
        self.centers = 2 * torch.stack([angle.cos(), angle.sin()], dim=1)
        self.swiss_noise = 0.2 / self.scale
        self.mixture_noise = 0.18

    def spiral(self, t: torch.Tensor) -> torch.Tensor:
        raw = torch.stack([t * t.cos(), t * t.sin()], dim=-1)
        return (raw - self.center) / self.scale

    def sample(self, name: str, n: int, gen: torch.Generator) -> torch.Tensor:
        if name == "gaussian":
            return randn(n, 2, gen, self.device)
        if name == "swiss_roll":
            t = (1.5 + 3 * torch.rand(n, device=self.device, generator=gen)) * math.pi
            return self.spiral(t) + self.swiss_noise * randn(n, 2, gen, self.device)
        if name == "gaussian_mixture":
            k = torch.randint(8, (n,), device=self.device, generator=gen)
            return self.centers[k] + self.mixture_noise * randn(n, 2, gen, self.device)
        raise ValueError(name)
