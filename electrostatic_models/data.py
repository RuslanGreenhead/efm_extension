"""Toy source and target laws. Existing v3.1 laws are unchanged."""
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
        self.two_centers = torch.tensor([[0., 1.5], [0., -1.5]], device=self.device)
        self.four_centers = torch.tensor(
            [[-1.5, 1.5], [1.5, 1.5], [-1.5, -1.5], [1.5, -1.5]],
            device=self.device)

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
        if name == "two_moons":
            k = torch.randint(2, (n,), device=self.device, generator=gen)
            t = math.pi * torch.rand(n, device=self.device, generator=gen)
            upper = torch.stack((t.cos() - 0.5, t.sin() - 0.5), dim=1)
            lower = torch.stack((0.5 - t.cos(), 0.5 - t.sin()), dim=1)
            points = 1.5 * torch.where(k[:, None] == 0, upper, lower)
            points[:, 1] += torch.where(k == 0, 0.3, -0.3)
            return points + 0.08 * randn(n, 2, gen, self.device)
        if name == "two_gaussians":
            return self.sample_two_gaussians(n, gen)[0]
        if name == "four_gaussians":
            k = torch.randint(4, (n,), device=self.device, generator=gen)
            return self.four_centers[k] + self.mixture_noise * randn(n, 2, gen, self.device)
        raise ValueError(name)

    def sample_two_gaussians(self, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Return points and their actual upper (0) or lower (1) source labels."""
        k = torch.randint(2, (n,), device=self.device, generator=gen)
        return self.two_centers[k] + self.mixture_noise * randn(n, 2, gen, self.device), k
